from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.distributions import Normal

from rsl_rl.modules.distribution import GaussianDistribution

import prepare
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import Entity
from mjlab.envs import mdp as env_mdp
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ===========================================================================
# Low-level controller (PD position servos)
# ===========================================================================

# FROZEN low-level control, imported from prepare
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
# Action interface: delta / incremental joint-position targets.
# ===========================================================================

# Per-control-step increment applied by a unit action, in joint-offset radians.
# At 50 Hz a sustained unit action traverses the full +-HAND_ACTION_SCALE range
# in 0.5 / DELTA_SCALE steps. At 0.1 (iteration 7) that was 5 steps / 0.10 s,
# and the rate limit cost 26% in settle_time; at 0.2 it is 2.5 steps / 0.05 s,
# which should recover the goal-switch transient while keeping the delta
# convention that produced the drop-rate win.
DELTA_SCALE = 0.2


@dataclass(kw_only=True)
class IntegratedJointPositionActionCfg(BaseActionCfg):
    """Delta convention: the policy commands a CHANGE to the previous target.

    The baseline term is absolute -- ``target = grasp_pose + HAND_ACTION_SCALE *
    action`` -- so a zero action snaps back to the grasp pose and every step's
    target is rebuilt from scratch. Here the term integrates instead::

        state <- clip(state + scale * action, -offset_limit, +offset_limit)
        target = grasp_pose + state

    so a zero action HOLDS the current target and small continuous corrections
    are the cheap default. ``state`` is clipped to ``+-HAND_ACTION_SCALE``, so
    the effective joint-offset scale is unchanged from the baseline, as the
    frozen-parameter list requires; only the way the policy reaches an offset
    changes. ``state`` resets to zero each episode, so the episode still starts
    exactly at the grasp pose.
    """

    offset_limit: float = HAND_ACTION_SCALE

    def __post_init__(self):
        self.transmission_type = TransmissionType.JOINT

    def build(self, env: "ManagerBasedRlEnv") -> "IntegratedJointPositionAction":
        return IntegratedJointPositionAction(self, env)


class IntegratedJointPositionAction(BaseAction):
    """Integrating position action; see IntegratedJointPositionActionCfg."""

    cfg: IntegratedJointPositionActionCfg

    def __init__(self, cfg: IntegratedJointPositionActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg=cfg, env=env)
        self._default_pos = self._entity.data.default_joint_pos[
            :, self._target_ids
        ].clone()
        self._offset_state = torch.zeros_like(self._raw_actions)
        self._limit = float(cfg.offset_limit)

    @property
    def offset_state(self) -> torch.Tensor:
        """The integrator state: the current joint offset from the grasp pose."""
        return self._offset_state

    def process_actions(self, actions: torch.Tensor) -> None:
        # Called once per control step (50 Hz), which is where the integration
        # belongs; apply_actions runs on every decimation substep.
        self._raw_actions[:] = actions
        self._offset_state = torch.clamp(
            self._offset_state + self._raw_actions * self._scale,
            -self._limit,
            self._limit,
        )
        self._processed_actions = self._default_pos + self._offset_state

    def apply_actions(self) -> None:
        encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
        self._entity.set_joint_position_target(
            self._processed_actions - encoder_bias, joint_ids=self._target_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self._offset_state[env_ids if env_ids is not None else slice(None)] = 0.0


def action_offset_state(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """The integrator state of the delta action term (rad, 17 joints).

    With an integrating interface the commanded offset is part of the system
    state, and the servo does not track it exactly under contact load, so
    without this term the policy cannot tell where its own integrator is.
    """
    return env.action_manager.get_term("hand_joint_pos").offset_state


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
        # Delta convention: the action is a per-step CHANGE to the target, and
        # the integrated offset is clipped to +-HAND_ACTION_SCALE so the
        # effective joint-offset scale matches the baseline.
        "hand_joint_pos": IntegratedJointPositionActionCfg(
            entity_name="robot",
            actuator_names=HAND_ACTUATOR_TARGETS,
            scale=DELTA_SCALE,
            offset_limit=HAND_ACTION_SCALE,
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
        "cube_ang_vel": ObservationTermCfg(
            func=cube_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05)
        ),
        "target_yaw": ObservationTermCfg(func=target_yaw),
        "yaw_err": ObservationTermCfg(func=yaw_error),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
        # Part of the delta action interface, not a free observation choice:
        # the integrator state is the commanded offset, which is now internal
        # state the policy would otherwise be blind to.
        "cmd_offset": ObservationTermCfg(func=action_offset_state),
    }
    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
        "critic": ObservationGroupCfg({**actor_terms}, enable_corruption=False),
    }

    # Reward: reach the target yaw, keep the cube held, stay smooth.
    #
    # This is iteration 1's reorientation shaping retried on top of the delta
    # action interface. Under the absolute interface it was a tie: the sharper
    # kernel and the L1 term did close the steady-state offset, but the L1
    # gradient does not vanish at zero error, so the policy overshot and settled
    # into a limit cycle whose extra slew cancelled the gain. An integrating
    # interface rate-limited to DELTA_SCALE cannot swing back and forth at the
    # same amplitude, so the cost side of that trade should be much smaller now,
    # while the premise still holds -- and is now the dominant error source, with
    # orient_rmse 0.174 against hold_err 0.108, i.e. mostly goal-switch transient.
    #
    # keep_held stays at the baseline 0.5, unlike iteration 1: drops are already
    # down to 1.4%, so there is no grasp to defend and raising it would only
    # confound the test.
    rewards = {
        "reorient": RewardTermCfg(
            func=reorient_reward, weight=1.0, params={"std": 0.12}
        ),
        "keep_held": RewardTermCfg(
            func=keep_held_reward, weight=0.5, params={"std": 0.04}
        ),
        "action_rate": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.05),
        # L1 reorientation penalty: constant-magnitude gradient near zero error.
        "reorient_reach": RewardTermCfg(func=reorient_l1, weight=-4.0),
    }

    return {
        "actuators": actuators,
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "sensors": (),
    }
