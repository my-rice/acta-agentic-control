"""MODIFIABLE controller for the OrcaHand joint-tracking benchmark.

This is the analogue of ASIA's `model.py`: the place to change the *controller*.
`build_controller()` returns the tunable pieces that `prepare.build_env_cfg`
splices onto the frozen contact-free tracking task:

  * ``actuators``     - the low-level PD position servos. You tune the gains
                        (HAND_KP / HAND_KD) and the action authority. The motor
                        torque limit and armature are HARDWARE and live frozen
                        in ``prepare.py`` (so you cannot tune the difficulty away).
  * ``actions``       - joint-position action term + action scale.
  * ``observations``  - what the policy sees: measured joints, the reference,
                        the tracking error, and the last action.
  * ``rewards``       - reward terms, weights and their forms (reshape freely).

You may also change the network / PPO hyperparameters in ``train.py``. The
selection metric (whole-trajectory joint tracking RMSE) lives in the frozen
``prepare.py`` and is computed independently of these rewards, so shaping the
reward differently is safe — it cannot inflate the metric.

Everything in this file is fair game to edit EXCEPT keep the actuator
``target_names_expr`` covering the 17 hand joints (that is the hardware, not a
knob), and keep the frozen torque limit / armature imported from ``prepare``.
"""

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
# Tunable low-level controller (PD position servos).
# ===========================================================================

HAND_KP = 8.0   # PD proportional gain (stiffness).
HAND_KD = 0.4   # PD derivative gain (damping).

# The 17 actuated hand joints (hardware — keep this covering all of them).
HAND_ACTUATOR_TARGETS = prepare.HAND_ACTUATOR_TARGETS

# Action = position-target offset from home, in radians. Scale 1.0 lets the
# policy command the full flexion range directly; lower it for finer authority.
HAND_ACTION_SCALE = 1.0

# FROZEN hardware (imported from prepare — do not shadow these with new values).
HAND_EFFORT_LIMIT = prepare.HAND_EFFORT_LIMIT
HAND_ARMATURE = prepare.HAND_ARMATURE
HAND_FRICTIONLOSS = prepare.HAND_FRICTIONLOSS

_COMMAND = "joint_ref"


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
# Observation / reward primitives that read the frozen reference command.
# ===========================================================================

def joint_ref(env: "ManagerBasedRlEnv", command_name: str = _COMMAND) -> torch.Tensor:
    """The current joint-position reference (rad), in the robot's joint order."""
    return env.command_manager.get_term(command_name).joint_ref


def joint_ref_vel(env: "ManagerBasedRlEnv", command_name: str = _COMMAND) -> torch.Tensor:
    """The current joint-velocity reference (rad/s)."""
    return env.command_manager.get_term(command_name).joint_ref_vel


def tracking_error(
    env: "ManagerBasedRlEnv", command_name: str = _COMMAND, asset_cfg=SceneEntityCfg("robot")
) -> torch.Tensor:
    """Per-joint reference-minus-measured position error (rad)."""
    robot: Entity = env.scene[asset_cfg.name]
    return env.command_manager.get_term(command_name).joint_ref - robot.data.joint_pos


def joint_tracking_reward(
    env: "ManagerBasedRlEnv", command_name: str = _COMMAND, std: float = 0.2,
    asset_cfg=SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Per-joint Gaussian kernel on the tracking error, averaged over joints.

    Averaging the exp OUTSIDE (one kernel per joint) keeps a live gradient on
    every joint independently — unlike a single kernel on the aggregate error,
    which saturates and abandons the hard, high-amplitude joints.
    """
    robot: Entity = env.scene[asset_cfg.name]
    err = env.command_manager.get_term(command_name).joint_ref - robot.data.joint_pos
    return torch.exp(-err.square() / std**2).mean(dim=-1)


def joint_tracking_l1(
    env: "ManagerBasedRlEnv", command_name: str = _COMMAND,
    asset_cfg=SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Mean absolute joint tracking error (a penalty; give it a NEGATIVE weight).

    L1 has a constant-magnitude gradient at any distance, so it keeps pulling the
    hand toward the reference even when a Gaussian kernel has saturated to zero
    — this is what lets the policy learn to reach the far, high-amplitude poses.
    """
    robot: Entity = env.scene[asset_cfg.name]
    err = env.command_manager.get_term(command_name).joint_ref - robot.data.joint_pos
    return err.abs().mean(dim=-1)


def joint_vel_tracking_reward(
    env: "ManagerBasedRlEnv", command_name: str = _COMMAND, std: float = 1.0,
    asset_cfg=SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Per-joint Gaussian kernel on the joint-velocity tracking error."""
    robot: Entity = env.scene[asset_cfg.name]
    verr = env.command_manager.get_term(command_name).joint_ref_vel - robot.data.joint_vel
    return torch.exp(-verr.square() / std**2).mean(dim=-1)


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
            use_default_offset=True,
        )
    }

    actor_terms = {
        "joint_pos": ObservationTermCfg(
            func=velocity_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        ),
        "joint_vel": ObservationTermCfg(
            func=velocity_mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05)
        ),
        "ref_pos": ObservationTermCfg(
            func=joint_ref, params={"command_name": _COMMAND}
        ),
        "ref_vel": ObservationTermCfg(
            func=joint_ref_vel, params={"command_name": _COMMAND}
        ),
        "track_err": ObservationTermCfg(
            func=tracking_error, params={"command_name": _COMMAND}
        ),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
        "critic": ObservationGroupCfg({**actor_terms}, enable_corruption=False),
    }

    rewards = {
        # Precision bonus: sharp Gaussian, high reward only when nearly on target.
        "track_pos": RewardTermCfg(
            func=joint_tracking_reward,
            weight=6.0,
            params={"command_name": _COMMAND, "std": 0.15},
        ),
        # Reaching drive: L1 penalty with a gradient that never vanishes, so the
        # policy learns to reach the far poses (not just polish the easy joints).
        "track_reach": RewardTermCfg(
            func=joint_tracking_l1, weight=-3.0, params={"command_name": _COMMAND}
        ),
        "track_vel": RewardTermCfg(
            func=joint_vel_tracking_reward,
            weight=0.5,
            params={"command_name": _COMMAND, "std": 1.0},
        ),
        "action_rate": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.001),
        "effort": RewardTermCfg(
            func=env_mdp.joint_torques_l2,
            weight=-1e-5,
            params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",))},
        ),
    }

    return {
        "actuators": actuators,
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "sensors": (),
    }
