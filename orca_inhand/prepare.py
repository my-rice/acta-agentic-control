from __future__ import annotations

import argparse
import copy
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as env_mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation.lift_cube_env_cfg import make_lift_cube_env_cfg
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.velocity import mdp as velocity_mdp

if TYPE_CHECKING:
    from mjlab.entity import Entity

# ---------------------------------------------------------------------------
# Paths.
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
HAND_XML = SCRIPT_DIR / "assets" / "orcahand" / "orcahand_standalone.xml"
assert HAND_XML.exists(), f"Missing hand MJCF bundle: {HAND_XML}"

RUN_POINTER = SCRIPT_DIR / "checkpoints" / "last_run.json"

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Seeds
SEED = 3742
CONFIRM_SEEDS = (101, 202)

# Compute budget
TRAIN_NUM_ENVS = 2048
NUM_STEPS_PER_ENV = 32
MAX_ITERATIONS = 400

EVAL_SEED = 777
EVAL_NUM_ENVS = 1024

TEST_SEED = 24601
TEST_NUM_ENVS = 2048

# Simulation and control timing (contact-rich: a slightly finer step and an
# elliptic friction cone keep the in-hand contacts stable).
SIM_TIMESTEP = 0.005
DECIMATION = 4  # -> 50 Hz control (step_dt = 0.02 s).
STEP_DT = SIM_TIMESTEP * DECIMATION

# ---------------------------------------------------------------------------
# Frozen HARDWARE (the tuning agent cannot change these).
# ---------------------------------------------------------------------------

# Actuator parameters.
HAND_EFFORT_LIMIT = 2.5   # max actuator torque [N.m]
HAND_ARMATURE = 0.005     # reflected rotor inertia [kg.m^2]
HAND_FRICTIONLOSS = 0.001

# Low-level control. FROZEN: on a task this hard, leaving the PD gains and the
# action scale open just widens the search over settings that destabilize the
# grasp, so they are fixed here and the tuning agent tunes only rewards,
# observations, and the PPO/learning setup.
HAND_KP = 3.0             # PD proportional gain (servo stiffness).
HAND_KD = 0.2             # PD derivative gain (servo damping).
HAND_ACTION_SCALE = 0.5   # policy-output offset scale added to the grasp pose.

# The hand is mounted PALM-UP so gravity cradles the object. This quaternion
# (180 deg about the y-axis) rotates the vendored hand's root so the palm faces
# +z; it was verified to make the cube settle stably in the fingers.
HAND_BASE_QUAT = (0.0, 0.0, 1.0, 0.0)

# The 17 actuated hand joints.
HAND_ACTUATOR_TARGETS = (
    "right_wrist",
    "right_t-.*",
    "right_i-.*",
    "right_m-.*",
    "right_r-.*",
    "right_p-.*",
)

# Cupping GRASP posture: the hand starts each episode holding this pose, and it
# is the neutral pose the policy's action offsets are added to (so a zero action
# simply keeps the grasp). Frozen so the difficulty cannot be tuned away.
GRASP_POSE: dict[str, float] = {
    "right_i-mcp": 0.5, "right_i-pip": 0.6,
    "right_m-mcp": 0.5, "right_m-pip": 0.6,
    "right_r-mcp": 0.5, "right_r-pip": 0.6,
    "right_p-mcp": 0.5, "right_p-pip": 0.6,
    "right_t-cmc": 0.2, "right_t-abd": 0.6, "right_t-mcp": 0.6, "right_t-pip": 0.5,
}
INIT_JOINT_POS = {".*": 0.0, **GRASP_POSE}

# Small per-joint reset jitter around the grasp (rad, +-).
INIT_POSE_NOISE = 0.05

# ---------------------------------------------------------------------------
# Object (the manipulated cube) — frozen task hardware.
# ---------------------------------------------------------------------------

CUBE_HALF = 0.022       # half-edge [m]  (full cube = 4.4 cm).
CUBE_MASS = 0.04        # [kg]
CUBE_FRICTION = (1.0, 0.01, 0.001)  # slide / spin / roll.
CUBE_RGBA = (0.85, 0.30, 0.20, 1.0)

# Rest pose of the cube in the palm, relative to the env origin (verified by a
# settling probe). The cube is respawned a touch above this and settles in.
CUBE_REST_POS = (-0.006, 0.191, 0.036)
CUBE_XY_JITTER = 0.004  # +- uniform xy spawn jitter [m].

# Below this height (relative to the env origin) the cube counts as DROPPED.
DROP_HEIGHT = -0.03

# ---------------------------------------------------------------------------
# Reorientation goal schedule.
# ---------------------------------------------------------------------------

# The cube has 4-fold rotational symmetry about the vertical axis, so yaw error
# is folded modulo this angle (a face looks identical every 90 deg). The folded
# error magnitude therefore lies in [0, OBJECT_SYMMETRY / 2] = [0, pi/4].
OBJECT_SYMMETRY = math.pi / 2

YAW_TARGET_MAX = 0.6    # target yaws sampled uniformly in +- this [rad] (~34 deg).

SETTLE_STEPS = 15       # 0.30 s at episode start (cube settles; not scored).
N_GOALS = 4             # target yaws visited per episode.
GOAL_STEPS = 40         # 0.80 s to reorient + hold per goal.
HOLD_STEPS = 20         # last part of each goal = steady-state "hold" window.

# A goal whose end-of-hold folded error is below this (and not dropped) counts
# as reached (for success_rate).
SUCCESS_THRESHOLD = 0.15  # rad (~8.6 deg).

# Selection metric: whole-trajectory reorientation error, a heavy penalty on
# dropping the object, and (added 2026-07-22) a smoothness penalty that makes the
# metric prefer human-like control over the high-frequency finger chatter a bare
# accuracy objective produces. `action_slew` is the mean per-step |Delta action|
# of the deterministic policy (see score_checkpoint); it is ~0.30 for a chattering
# baseline and ~0.10 for a smooth policy, so SMOOTH_LAMBDA=0.3 charges the buzz
# ~0.09 and a smooth policy ~0.03.
DROP_LAMBDA = 1.0
SMOOTH_LAMBDA = 0.3
VALIDATION_METRIC = "reorient_score"  # = orient_rmse + DROP_LAMBDA*drop_rate + SMOOTH_LAMBDA*action_slew

TRAJ_STEPS = SETTLE_STEPS + N_GOALS * GOAL_STEPS
EPISODE_LENGTH_S = TRAJ_STEPS * STEP_DT


def _build_schedule() -> dict[str, torch.Tensor]:
    """Per-step schedule (length TRAJ_STEPS), shared by all envs.

    For each step: the goal index it belongs to (SETTLE = -1), whether the step
    is scored at all (settle steps are not), and whether it is inside a goal's
    steady-state hold window.
    """
    goal_idx, is_scored, is_hold = [], [], []
    for _ in range(SETTLE_STEPS):
        goal_idx.append(-1); is_scored.append(False); is_hold.append(False)
    for g in range(N_GOALS):
        for j in range(GOAL_STEPS):
            goal_idx.append(g)
            is_scored.append(True)
            is_hold.append(j >= GOAL_STEPS - HOLD_STEPS)
    return {
        "goal_idx": torch.tensor(goal_idx, dtype=torch.long),
        "is_scored": torch.tensor(is_scored, dtype=torch.bool),
        "is_hold": torch.tensor(is_hold, dtype=torch.bool),
    }


def quat_yaw(quat: torch.Tensor) -> torch.Tensor:
    """Yaw (rotation about world-z) of a wxyz quaternion, in [-pi, pi]."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def folded_yaw_error(cube_quat: torch.Tensor, target_yaw: torch.Tensor) -> torch.Tensor:
    """Signed yaw error to the target, folded by the object's symmetry.

    Result lies in [-OBJECT_SYMMETRY/2, +OBJECT_SYMMETRY/2] — the shortest
    rotation about z that brings a symmetry-equivalent face onto the target.
    """
    e = quat_yaw(cube_quat) - target_yaw
    return e - OBJECT_SYMMETRY * torch.round(e / OBJECT_SYMMETRY)


class CubeReorientCommand(CommandTerm):
    """In-hand yaw-reorientation goal for the cube.

    Each episode resamples ``N_GOALS`` target yaws and respawns the cube in the
    palm at a random yaw. Exposes ``target_yaw`` / ``target_quat`` for the
    controller's observations, and reports ``error_orient`` (the folded yaw error
    read straight off the cube's pose) plus a ``dropped`` flag — both ground
    truth, independent of the reward.
    """

    cfg: "CubeReorientCommandCfg"
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: "CubeReorientCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.robot_name]
        self.cube: Entity = env.scene[cfg.object_name]

        sched = _build_schedule()
        self.sched_goal = sched["goal_idx"].to(self.device)
        self.sched_scored = sched["is_scored"].to(self.device)
        self.sched_hold = sched["is_hold"].to(self.device)
        self._t_max = TRAJ_STEPS - 1

        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_yaws = torch.zeros(self.num_envs, N_GOALS, device=self.device)
        self.target_yaw = torch.zeros(self.num_envs, device=self.device)
        self.target_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.target_quat[:, 0] = 1.0

        self.metrics["error_orient"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["dropped"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.target_quat

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        # Fresh target yaws for this episode.
        self.goal_yaws[env_ids] = (
            2.0 * YAW_TARGET_MAX * torch.rand(n, N_GOALS, device=self.device) - YAW_TARGET_MAX
        )
        self.time_steps[env_ids] = 0

        # Respawn the cube in the palm: rest pose + xy jitter + random yaw.
        origins = self._env.scene.env_origins[env_ids]
        pos = torch.tensor(CUBE_REST_POS, device=self.device).expand(n, 3).clone()
        pos[:, :2] += (2.0 * torch.rand(n, 2, device=self.device) - 1.0) * CUBE_XY_JITTER
        pos = pos + origins
        yaw0 = 2.0 * math.pi * torch.rand(n, device=self.device) - math.pi
        quat = torch.zeros(n, 4, device=self.device)
        quat[:, 0] = torch.cos(yaw0 / 2.0)
        quat[:, 3] = torch.sin(yaw0 / 2.0)
        pose = torch.cat([pos, quat], dim=-1)
        self.cube.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.cube.write_root_link_velocity_to_sim(
            torch.zeros(n, 6, device=self.device), env_ids=env_ids
        )
        self._compute_ref()

    def _update_command(self) -> None:
        self.time_steps = torch.clamp(self.time_steps + 1, max=self._t_max)
        self._compute_ref()

    def _compute_ref(self) -> None:
        g = self.sched_goal[self.time_steps].clamp(min=0)  # SETTLE (-1) -> goal 0.
        self.target_yaw = self.goal_yaws.gather(1, g.unsqueeze(-1)).squeeze(-1)
        self.target_quat = torch.zeros_like(self.target_quat)
        self.target_quat[:, 0] = torch.cos(self.target_yaw / 2.0)
        self.target_quat[:, 3] = torch.sin(self.target_yaw / 2.0)

    def _cube_height_rel(self) -> torch.Tensor:
        return self.cube.data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]

    def _update_metrics(self) -> None:
        err = folded_yaw_error(self.cube.data.root_link_quat_w, self.target_yaw)
        self.metrics["error_orient"] = err.abs()
        self.metrics["dropped"] = (self._cube_height_rel() < DROP_HEIGHT).float()

    def _debug_vis_impl(self, visualizer) -> None:
        """PURELY VISUAL: two arrows above the cube — the cube's current yaw
        (orange) and the desired yaw (green). They coincide exactly when the
        (symmetry-folded) reorientation goal is met. No effect on the simulation.
        """
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return
        cube_quat = self.cube.data.root_link_quat_w
        cur_yaw = quat_yaw(cube_quat)
        # Desired yaw = the nearest symmetry-equivalent of the target, so the
        # green arrow lands on the orange one at zero folded error.
        des_yaw = cur_yaw - folded_yaw_error(cube_quat, self.target_yaw)
        pos = self.cube.data.root_link_pos_w
        length = 0.09
        z_off = CUBE_HALF + 0.015
        for b in env_indices:
            origin = pos[b].detach().cpu().numpy().copy()
            origin[2] += z_off
            cy = float(cur_yaw[b].item())
            dy = float(des_yaw[b].item())
            cur_end = origin + length * np.array([np.cos(cy), np.sin(cy), 0.0])
            des_end = origin + length * np.array([np.cos(dy), np.sin(dy), 0.0])
            visualizer.add_arrow(origin, des_end, (0.1, 0.9, 0.2, 0.95),
                                 width=0.010, label=f"target_{b}")
            visualizer.add_arrow(origin, cur_end, (1.0, 0.55, 0.0, 0.95),
                                 width=0.010, label=f"current_{b}")


@dataclass(kw_only=True)
class CubeReorientCommandCfg(CommandTermCfg):
    robot_name: str = "robot"
    object_name: str = "cube"

    def build(self, env: ManagerBasedRlEnv) -> CubeReorientCommand:
        return CubeReorientCommand(self, env)


# ---------------------------------------------------------------------------
# Scene specs.
# ---------------------------------------------------------------------------

def get_hand_spec() -> mujoco.MjSpec:
    """Fixed-base Orcahand (right), reoriented PALM-UP, floor stripped."""
    spec = mujoco.MjSpec.from_file(str(HAND_XML))
    spec.body("right_tower").quat = list(HAND_BASE_QUAT)
    # Neutralize the standalone viewer's ground plane: keep it for visual context
    # but disable its collisions so a dropped cube just falls away (contacts now
    # matter, and we detect drops by height, not by hitting a floor).
    for g in spec.geoms:
        if g.name == "floor":
            g.contype = 0
            g.conaffinity = 0
    return spec


def get_cube_spec() -> mujoco.MjSpec:
    """A single free-floating cube — the manipulated object."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="object")
    body.add_freejoint(name="cube_joint")
    body.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(CUBE_HALF,) * 3,
        mass=CUBE_MASS,
        rgba=CUBE_RGBA,
        friction=CUBE_FRICTION,
    )
    return spec


# ---------------------------------------------------------------------------
# Environment assembly.
# ---------------------------------------------------------------------------

def _robot_cfg(controller: dict) -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=dict(INIT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        collisions=(),  # geoms carry their own contype/conaffinity in the MJCF.
        spec_fn=get_hand_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(controller["actuators"]),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


def build_env_cfg(controller: dict) -> ManagerBasedRlEnvCfg:
    """Assemble the contact-rich in-hand reorientation task with the controller.

    `controller` (from `model.build_controller()`) provides the tunable pieces:
    ``actuators`` (PD gains within the torque limit), ``actions``,
    ``observations`` and ``rewards``. Everything else is frozen.
    """
    cfg = make_lift_cube_env_cfg()

    # Scene: fixed hand + one free cube. No pedestal, no terrain.
    cfg.scene.terrain = None
    cfg.scene.entities = {
        "robot": _robot_cfg(controller),
        "cube": EntityCfg(spec_fn=get_cube_spec),
    }
    cfg.scene.sensors = ()

    # Agent-defined controller.
    cfg.actions = controller["actions"]
    cfg.observations = controller["observations"]
    cfg.rewards = controller["rewards"]

    # Reorientation goal command.
    cfg.commands = {
        "reorient": CubeReorientCommandCfg(
            resampling_time_range=(EPISODE_LENGTH_S, EPISODE_LENGTH_S),
            debug_vis=False,
        )
    }

    # Terminations: time-out (+ NaN guard). Dropping is scored, not terminal, so
    # every episode contributes the same number of scored steps.
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=velocity_mdp.time_out, time_out=True),
        "nan_detection": TerminationTermCfg(func=env_mdp.nan_detection),
    }

    # Events: reset the hand to the grasp pose (+ small jitter) each episode. The
    # cube is respawned by the command's resample.
    cfg.events = {
        "reset_robot_joints": EventTermCfg(
            func=velocity_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-INIT_POSE_NOISE, INIT_POSE_NOISE),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    # Sim / timing. Contacts are ENABLED (this is a contact-rich task); gravity
    # and joint limits stay active.
    cfg.sim = SimulationCfg(
        nconmax=140,
        njmax=400,
        mujoco=MujocoCfg(
            timestep=SIM_TIMESTEP,
            iterations=10,
            ls_iterations=20,
            impratio=10,
            cone="elliptic",
            # Contacts stay ON (this is a contact-rich task); only MULTICCD is
            # disabled — the hand meshes carry a small margin it can't handle.
            disableflags=("multiccd",),
        ),
    )
    cfg.decimation = DECIMATION
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.curriculum = {}

    cfg.observations["actor"].nan_policy = "sanitize"
    cfg.observations["critic"].nan_policy = "sanitize"
    return cfg


# ---------------------------------------------------------------------------
# Training driver (single budgeted headless PPO run).
# ---------------------------------------------------------------------------

def train_once(env_cfg: ManagerBasedRlEnvCfg, agent_cfg, log_dir: str | Path) -> str:
    """Run one budgeted PPO training on GPU (headless) and return the last ckpt.

    The compute budget (num_envs, num_steps_per_env, max_iterations) is FROZEN
    here regardless of what the agent set, so runs stay comparable and bounded.
    """
    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()

    env_cfg = copy.deepcopy(env_cfg)
    agent_cfg = copy.deepcopy(agent_cfg)

    env_cfg.seed = SEED
    env_cfg.scene.num_envs = TRAIN_NUM_ENVS
    agent_cfg.seed = SEED
    agent_cfg.num_steps_per_env = NUM_STEPS_PER_ENV
    agent_cfg.max_iterations = MAX_ITERATIONS
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = ManipulationOnPolicyRunner(env, asdict(agent_cfg), str(log_dir), DEVICE)
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=True,
    )
    env.close()

    ckpts = sorted(
        log_dir.glob("model_*.pt"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not ckpts:
        raise RuntimeError(f"No checkpoint produced in {log_dir}.")
    return str(ckpts[-1])


# ---------------------------------------------------------------------------
# The scorer (ground-truth metric).
# ---------------------------------------------------------------------------

@torch.inference_mode()
def score_checkpoint(
    env_cfg: ManagerBasedRlEnvCfg,
    agent_cfg,
    checkpoint_path: str | Path,
    seed: int,
    num_envs: int,
) -> dict[str, float]:
    """Deterministic, seeded, many-env rollout scorer.

    Returns:
      * ``reorient_score`` -- the SELECTION metric (minimize):
                              ``orient_rmse + DROP_LAMBDA*drop_rate
                                + SMOOTH_LAMBDA*action_slew``;
      * ``orient_rmse``    -- RMS folded yaw error (rad) over all goal steps;
      * ``hold_err``       -- RMS folded yaw error over the steady-state hold
                              windows (report);
      * ``drop_rate``      -- fraction of envs whose cube fell below the palm at
                              any goal step;
      * ``success_rate``   -- fraction of (env, goal) pairs whose end-of-hold
                              folded error is below SUCCESS_THRESHOLD and whose
                              cube was not dropped;
      * ``settle_time``    -- mean time (s) after a goal switch until the folded
                              error first drops below SUCCESS_THRESHOLD;
      * ``action_slew``    -- mean per-step |Delta action| of the deterministic
                              policy (control smoothness; lower = less chatter);
      * ``action_slew_rad_s`` -- the same, expressed as joint slew in rad/s
                              (``action_slew * HAND_ACTION_SCALE / STEP_DT``; report).
    All are read directly from the simulator, independent of the reward.
    """
    env_cfg = copy.deepcopy(env_cfg)
    agent_cfg = copy.deepcopy(agent_cfg)

    env_cfg.seed = seed
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False

    env = ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, DEVICE)
    runner.load(
        str(checkpoint_path), load_cfg={"actor": True}, strict=True, map_location=DEVICE
    )
    policy = runner.get_inference_policy(device=DEVICE)

    command: CubeReorientCommand = env.unwrapped.command_manager.get_term("reorient")
    cube = env.unwrapped.scene["cube"]
    origins_z = env.unwrapped.scene.env_origins[:, 2]
    horizon = int(env.unwrapped.max_episode_length)

    err = torch.zeros(TRAJ_STEPS, num_envs, device=DEVICE)      # folded |yaw err|
    dropped = torch.zeros(TRAJ_STEPS, num_envs, device=DEVICE)  # cube below palm
    filled = torch.zeros(TRAJ_STEPS, dtype=torch.bool, device=DEVICE)

    act_list = []  # deterministic policy actions, per step (for the slew metric).
    obs, _ = env.reset()
    for _ in range(horizon):
        act = policy(obs)
        act_list.append(act.detach())
        obs, _, _, _ = env.step(act)
        t = int(command.time_steps[0].item())  # all envs share the clock at eval.
        err[t] = folded_yaw_error(cube.data.root_link_quat_w, command.target_yaw).abs()
        dropped[t] = (cube.data.root_link_pos_w[:, 2] - origins_z < DROP_HEIGHT).float()
        filled[t] = True

    env.close()

    # Control smoothness: mean per-step |Delta action| of the (deterministic)
    # policy over the whole rollout. Cheap chatter proxy; folded into the metric.
    A = torch.stack(act_list)  # (horizon, num_envs, action_dim)
    action_slew = float((A[1:] - A[:-1]).abs().mean().item())

    valid = filled.nonzero().flatten()
    err = err[valid]
    dropped = dropped[valid]
    scored = command.sched_scored[valid]
    hold = command.sched_hold[valid]
    goal = command.sched_goal[valid]

    orient_rmse = float(err[scored].square().mean().sqrt().item())
    hold_err = (
        float(err[hold].square().mean().sqrt().item()) if bool(hold.any()) else float("nan")
    )
    # An env "dropped" if the cube was below the palm at any scored step.
    drop_rate = float((dropped[scored].sum(dim=0) > 0).float().mean().item())

    # Per-goal end-of-hold success + settle time, from the schedule.
    successes: list[float] = []
    settle_times: list[float] = []
    thr = SUCCESS_THRESHOLD
    goal_list = goal.tolist()
    hold_list = hold.tolist()
    for g in range(N_GOALS):
        idx = [i for i, gg in enumerate(goal_list) if gg == g]
        if not idx:
            continue
        seg = err[idx]                     # (seg_len, num_envs)
        seg_drop = dropped[idx].sum(dim=0) > 0
        end_err = seg[-1]                  # folded error at the goal's last step
        successes.append(float(((end_err < thr) & (~seg_drop)).float().mean().item()))
        below = seg < thr
        reached = below.any(dim=0)
        first = torch.where(
            reached, below.float().argmax(dim=0),
            torch.full_like(reached, seg.shape[0], dtype=torch.long),
        )
        settle_times.append(float((first.float() * STEP_DT).mean().item()))

    reorient_score = orient_rmse + DROP_LAMBDA * drop_rate + SMOOTH_LAMBDA * action_slew

    return {
        "reorient_score": reorient_score,
        "orient_rmse": orient_rmse,
        "hold_err": hold_err,
        "drop_rate": drop_rate,
        "success_rate": float(sum(successes) / len(successes)) if successes else float("nan"),
        "settle_time": float(sum(settle_times) / len(settle_times)) if settle_times else float("nan"),
        "action_slew": action_slew,
        "action_slew_rad_s": action_slew * HAND_ACTION_SCALE / STEP_DT,
    }


def make_log_dir(experiment_name: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return SCRIPT_DIR / "logs" / experiment_name / stamp


# ---------------------------------------------------------------------------
# Sanity check / viewer calibration.
# ---------------------------------------------------------------------------

def _launch_viewer() -> None:
    """Static look at the palm-up hand cupping the cube at its rest pose."""
    import mujoco.viewer as viewer

    spec = get_hand_spec()
    body = spec.worldbody.add_body(name="object", pos=list(CUBE_REST_POS))
    body.add_freejoint(name="cube_joint")
    body.add_geom(
        name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=(CUBE_HALF,) * 3,
        mass=CUBE_MASS, rgba=CUBE_RGBA, friction=CUBE_FRICTION,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    for name, val in GRASP_POSE.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)
    viewer.launch(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare / validate the Orcahand in-hand reorientation benchmark.")
    parser.add_argument("--viewer", action="store_true", help="Launch the hand viewer.")
    args = parser.parse_args()

    if args.viewer:
        _launch_viewer()
        return

    print(f"[prepare] device={DEVICE}")
    model_c = get_hand_spec().compile()
    print(f"[prepare] hand compiled: njnt={model_c.njnt} nq={model_c.nq}")
    print(f"[prepare] cube: half={CUBE_HALF} mass={CUBE_MASS} rest={CUBE_REST_POS}")
    print(f"[prepare] goals={N_GOALS} yaw_max={YAW_TARGET_MAX} symmetry={OBJECT_SYMMETRY:.3f}")
    print(f"[prepare] traj_steps={TRAJ_STEPS} episode_s={EPISODE_LENGTH_S:.3f} "
          f"(settle={SETTLE_STEPS} goal={GOAL_STEPS} hold={HOLD_STEPS} steps)")

    import model  # lazy: only needed for the end-to-end sanity check.

    controller = model.build_controller()
    env_cfg = build_env_cfg(controller)
    env_cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    command = env.unwrapped.command_manager.get_term("reorient")
    cube = env.unwrapped.scene["cube"]
    obs = env.get_observations()
    action_dim = env.num_actions
    zero = torch.zeros((env.num_envs, action_dim), device=env.unwrapped.device)
    for _ in range(TRAJ_STEPS):
        obs, rew, dones, _ = env.step(zero)
    z_rel = (cube.data.root_link_pos_w[:, 2] - env.unwrapped.scene.env_origins[:, 2])
    print(f"[prepare] action_dim={action_dim} obs_groups={list(obs.keys())}")
    print(f"[prepare] actor_obs_dim={obs['policy'].shape if 'policy' in obs else [o.shape for o in obs.values()]}")
    print(f"[prepare] zero-action orient_err(mean)={command.metrics['error_orient'].mean().item():.4f} rad")
    print(f"[prepare] zero-action cube_height_rel(mean)={z_rel.mean().item():.4f} m "
          f"(dropped if < {DROP_HEIGHT})")
    print(f"[prepare] reward(mean)={rew.mean().item():.4f}  OK")
    env.close()


if __name__ == "__main__":
    main()
