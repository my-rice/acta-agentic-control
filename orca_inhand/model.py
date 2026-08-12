from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.distributions import Normal

from rsl_rl.modules.distribution import GaussianDistribution

import prepare
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import Entity
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ===========================================================================
# Low-level controller (PD position servos)
# ===========================================================================

HAND_KP = prepare.HAND_KP
HAND_KD = prepare.HAND_KD
HAND_ACTION_SCALE = prepare.HAND_ACTION_SCALE

# The 17 actuated hand joints (keep this covering all of them).
HAND_ACTUATOR_TARGETS = prepare.HAND_ACTUATOR_TARGETS

# FROZEN hardware, imported from prepare.
HAND_EFFORT_LIMIT = prepare.HAND_EFFORT_LIMIT
HAND_ARMATURE = prepare.HAND_ARMATURE
HAND_FRICTIONLOSS = prepare.HAND_FRICTIONLOSS

_COMMAND = "reorient"
_OBJECT = "cube"


# ===========================================================================
# Custom action distribution: clamps log-std to avoid entropy runaway.
# ===========================================================================

class ClampedLogStdGaussian(GaussianDistribution):
    """Gaussian with log-std clamped to [log_std_min, log_std_max]."""

    def __init__(
        self,
        output_dim: int,
        init_std: float = 1.0,
        std_type: str = "log",
        log_std_min: float = -4.0,
        log_std_max: float = 1.0,
    ) -> None:
        super().__init__(output_dim=output_dim, init_std=init_std, std_type=std_type)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def update(self, mlp_output: torch.Tensor) -> None:
        mean = mlp_output
        if self.std_type == "log":
            log_std = torch.clamp(self.log_std_param, self.log_std_min, self.log_std_max)
            std = torch.exp(log_std).expand_as(mean)
        else:
            super().update(mlp_output)
            return
        self._distribution = Normal(mean, std)


# ===========================================================================
# Observation / reward primitives that read the cube pose and the goal.
# ===========================================================================

def _cmd(env: "ManagerBasedRlEnv"):
    return env.command_manager.get_term(_COMMAND)


def yaw_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Signed folded yaw error to the target (rad), shape (num_envs, 1)."""
    cube: Entity = env.scene[_OBJECT]
    err = prepare.folded_yaw_error(cube.data.root_link_quat_w, _cmd(env).target_yaw)
    return err.unsqueeze(-1)


def target_yaw(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """The current target yaw (rad), shape (num_envs, 1)."""
    return _cmd(env).target_yaw.unsqueeze(-1)


def cube_quat(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """The cube orientation quaternion (wxyz)."""
    return env.scene[_OBJECT].data.root_link_quat_w


def cube_pos_rel(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Cube position relative to its resting pose in the palm (m)."""
    cube: Entity = env.scene[_OBJECT]
    rest = torch.tensor(prepare.CUBE_REST_POS, device=cube.data.root_link_pos_w.device)
    return cube.data.root_link_pos_w - env.scene.env_origins - rest


def cube_ang_vel(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Cube angular velocity in the world frame (rad/s)."""
    return env.scene[_OBJECT].data.root_link_ang_vel_w


def reorient_reward(env: "ManagerBasedRlEnv", std: float = 0.25) -> torch.Tensor:
    """Gaussian kernel on the folded yaw error — drives the cube to the target."""
    cube: Entity = env.scene[_OBJECT]
    err = prepare.folded_yaw_error(cube.data.root_link_quat_w, _cmd(env).target_yaw)
    return torch.exp(-err.square() / std**2)


def reorient_l1(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Absolute folded yaw error (a penalty; give it a NEGATIVE weight).

    L1 has a constant-magnitude gradient at any distance, so it keeps pulling the
    cube toward the target even where the Gaussian kernel has saturated.
    """
    cube: Entity = env.scene[_OBJECT]
    err = prepare.folded_yaw_error(cube.data.root_link_quat_w, _cmd(env).target_yaw)
    return err.abs()


def joint_deviation_l2(
    env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Squared deviation of the selected joints from their default pose.

    A penalty; give it a NEGATIVE weight. Used on the finger ABDUCTION joints:
    a per-joint diagnostic on the iteration-5 policy showed the reorientation is
    driven mostly by lateral abduction sweeps (r-abd 0.70, m-abd 0.69 mean
    |action|) rather than by fingertip flexion (pip 0.38-0.44), i.e. the cube is
    shoved sideways by the flanks of the fingers instead of being rolled. Making
    lateral travel expensive leaves fingertip flexion as the cheap way to turn it.
    """
    asset: Entity = env.scene[asset_cfg.name]
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.square(q - q0).sum(dim=-1)


def keep_held_reward(env: "ManagerBasedRlEnv", std: float = 0.04) -> torch.Tensor:
    """Gaussian kernel on how far the cube has slipped from its resting pose.

    Rewards keeping the object cradled in the palm — the policy must reorient
    WITHOUT dropping or squeezing it out of the hand.
    """
    return torch.exp(-cube_pos_rel(env).square().sum(dim=-1) / std**2)


# ===========================================================================
# The controller.
# ===========================================================================

def build_controller() -> dict:
    actuators = (
        BuiltinPositionActuatorCfg(
            target_names_expr=HAND_ACTUATOR_TARGETS,
            stiffness=HAND_KP,
            damping=HAND_KD,
            effort_limit=HAND_EFFORT_LIMIT,   # FROZEN hardware.
            armature=HAND_ARMATURE,           # FROZEN hardware.
            frictionloss=HAND_FRICTIONLOSS,   # FROZEN hardware.
        ),
    )

    actions: dict[str, ActionTermCfg] = {
        "hand_joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=HAND_ACTUATOR_TARGETS,
            scale=HAND_ACTION_SCALE,
            use_default_offset=True,  # offsets are added to the grasp pose.
        )
    }

    actor_terms = {
        "joint_pos": ObservationTermCfg(
            func=velocity_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        ),
        "joint_vel": ObservationTermCfg(
            func=velocity_mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05)
        ),
        "cube_pos": ObservationTermCfg(
            func=cube_pos_rel, noise=Unoise(n_min=-0.002, n_max=0.002)
        ),
        "cube_quat": ObservationTermCfg(
            func=cube_quat, noise=Unoise(n_min=-0.01, n_max=0.01)
        ),
        # 3-step history (current + 2 past) on the two terms that carry the
        # error dynamics: from a single frame the policy cannot tell whether the
        # cube is turning toward the target or already past it, which is what a
        # policy that lunges and then parks at an offset would be missing.
        "cube_ang_vel": ObservationTermCfg(
            func=cube_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05),
            history_length=3,
        ),
        "target_yaw": ObservationTermCfg(func=target_yaw),
        "yaw_err": ObservationTermCfg(func=yaw_error, history_length=3),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
        "critic": ObservationGroupCfg({**actor_terms}, enable_corruption=False),
    }

    # BASELINE reward: reach the target yaw, keep the cube held, stay smooth.
    rewards = {
        "reorient": RewardTermCfg(
            func=reorient_reward, weight=1.0, params={"std": 0.25}
        ),
        # Raised from 0.5: the L1 term below pushes harder near the target and
        # shakes the cube loose more often, so the anti-drop side has to hold up
        # its end of the trade.
        "keep_held": RewardTermCfg(
            func=keep_held_reward, weight=1.5, params={"std": 0.04}
        ),
        "action_rate": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.05),
        # L1 reorientation penalty. The Gaussian kernel above flattens out as the
        # error goes to zero, so the last few degrees earn almost nothing; L1 keeps
        # a constant-magnitude pull all the way onto the target.
        "reorient_reach": RewardTermCfg(func=reorient_l1, weight=-2.0),
        # Penalize lateral finger travel so the cube has to be rolled with the
        # fingertips rather than swept sideways by the flanks of the fingers.
        # The thumb's abduction is deliberately excluded: it is opposition, i.e.
        # what pins the cube against the palm, not part of the sweeping shortcut.
        "abduction_deviation": RewardTermCfg(
            func=joint_deviation_l2,
            weight=-0.15,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(
                        "right_i-abd", "right_m-abd", "right_r-abd", "right_p-abd",
                    ),
                )
            },
        ),
    }

    return {
        "actuators": actuators,
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "sensors": (),
    }
