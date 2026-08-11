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

HAND_KP = 2.0   # PD proportional gain (stiffness).
# A transition drives joints to ~11 rad/s, where KD = 0.1 costs 1.1 N.m of
# torque opposing the commanded motion — nearly half the frozen 2.5 N.m budget,
# on top of the ~0.9 N.m the acceleration itself needs. The holds do not rely on
# this damping (they sit at 0.03 rad/s under active policy control), so hand the
# torque back to tracking.
HAND_KD = 0.02  # PD derivative gain (damping).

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


def joint_ref_step_delta(
    env: "ManagerBasedRlEnv", command_name: str = _COMMAND, steps: int = 1
) -> torch.Tensor:
    """How far the reference will move over the next `steps` control steps (rad).

    A *delta*, not a copy of the reference, and a single horizon: 17 extra inputs
    rather than the 51 that made iteration 4's absolute three-horizon lookahead
    unaffordable. The residual transition error is about a third of one control
    step of lag, so one step ahead is the horizon that matters.
    """
    cmd = env.command_manager.get_term(command_name)
    t = torch.clamp(cmd.time_steps + steps, max=prepare.TRAJ_STEPS - 1)
    env_ids = torch.arange(cmd.num_envs, device=cmd.device)
    w_from = cmd.waypoints[env_ids, cmd.sched_from[t]]
    w_to = cmd.waypoints[env_ids, cmd.sched_to[t]]
    return w_from + (w_to - w_from) * cmd.sched_s[t].unsqueeze(-1) - cmd.joint_ref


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
        "ref_step": ObservationTermCfg(
            func=joint_ref_step_delta, params={"command_name": _COMMAND, "steps": 1}
        ),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
        "critic": ObservationGroupCfg({**actor_terms}, enable_corruption=False),
    }

    rewards = {
        # Kernel width matched to the error the policy actually operates at.
        # With ~0.5 rad of exploration dither, a std of 0.15 returns exp(-7) and
        # the term is switched off for the whole run, leaving only L1 — whose
        # gradient is constant and so carries no information about being close.
        "track_pos": RewardTermCfg(
            func=joint_tracking_reward,
            weight=1.0,
            params={"command_name": _COMMAND, "std": 0.35},
        ),
        "action_rate": RewardTermCfg(func=env_mdp.action_rate_l2, weight=-0.001),
        # L1 far-field pull: the Gaussian above is flat beyond ~2*std, so it gives
        # no direction to a joint that is far from its reference. L1 has a constant
        # gradient at any distance and is what makes the high-amplitude poses
        # reachable; the narrow Gaussian still supplies the fine near-zero shaping.
        "track_reach": RewardTermCfg(
            func=joint_tracking_l1, weight=-1.0, params={"command_name": _COMMAND}
        ),
        "track_vel": RewardTermCfg(
            func=joint_vel_tracking_reward,
            weight=0.0,
            params={"command_name": _COMMAND, "std": 1.0},
        ),
    }

    return {
        "actuators": actuators,
        "actions": actions,
        "observations": observations,
        "rewards": rewards,
        "sensors": (),
    }
