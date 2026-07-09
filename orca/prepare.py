"""FROZEN task + evaluation harness for the OrcaHand joint-tracking benchmark.

This file is the ground truth of the benchmark and MUST NOT be modified during
experiments (it is the analogue of ASIA's read-only `prepare.py`). It defines a
CONTACT-FREE dexterous-hand control task:

  * the robot (fixed-base OrcaHand, loaded from the vendored MJCF bundle) with
    contacts globally DISABLED, so the dynamics are a pure articulated tree +
    gravity + torque-limited position servos (smooth, deterministic, cheap);
  * a set of named target hand configurations (open, power-grasp, pinch, point,
    spread, tripod) as 17-D joint-angle vectors;
  * the frozen `JointTrackingCommand`, which each episode builds a smooth
    (min-jerk) reference trajectory that sweeps through a seeded-random
    permutation of those poses, exposes it to the policy, and reports the
    physical joint tracking error read straight off the simulator;
  * all fixed constants (seeds, compute budget, sim settings, episode schedule,
    success threshold, and the actuator HARDWARE limits: torque + armature);
  * `build_env_cfg(controller)` which splices the agent's controller
    (from `model.py`) onto this frozen task,
  * `train_once(...)` a single budgeted headless PPO run, and
  * `score_checkpoint(...)` THE untouchable scorer: a deterministic, seeded,
    many-env rollout that returns the mean whole-trajectory joint tracking RMSE.

The selection metric is `track_rmse` (MINIMIZE): the RMS joint-position tracking
error (radians) accumulated over the whole evaluation trajectory. It is a
physical quantity read straight off the simulator, so it is independent of the
reward the agent edits and cannot be reward-hacked.

WHY the difficulty is real even though the hand is fully actuated: the reference
moves fast under a FROZEN torque limit and a FROZEN armature (rotor inertia), so
a naive fixed-gain PD lags and overshoots on the transitions. The torque limit
and armature live here (they are hardware, not tuning knobs) precisely so the
agent cannot make tracking trivial by handing itself more actuator authority.
"""

from __future__ import annotations

import argparse
import copy
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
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

# ---------------------------------------------------------------------------
# FROZEN constants (the benchmark protocol). DO NOT CHANGE during experiments.
# ---------------------------------------------------------------------------

# Seeds. The training seed is fixed so that runs differ only by the agent's
# controller / hyperparameter changes. Extra seeds confirm a candidate before a
# final `keep` (see PROGRAM.md).
SEED = 3742
CONFIRM_SEEDS = (101, 202)

# Compute budget (fixed, like ASIA's fold_time_budget). The agent tunes the
# learning hyperparameters, NOT the amount of compute. Contact-free dynamics are
# cheap, so runs are fast and this batch fits comfortably on an 11 GiB GPU.
TRAIN_NUM_ENVS = 2048
NUM_STEPS_PER_ENV = 32
MAX_ITERATIONS = 400  # TEMP calibration value (final TBD after runs).

# Deterministic evaluation batch used by the scorer (the "validation set").
EVAL_SEED = 777
EVAL_NUM_ENVS = 1024

# Held-out evaluation used only by test.py (never for keep/discard decisions).
TEST_SEED = 24601
TEST_NUM_ENVS = 2048

# ---- Simulation / control timing (FROZEN). --------------------------------
SIM_TIMESTEP = 0.004
DECIMATION = 5  # -> 50 Hz control (step_dt = 0.02 s).
STEP_DT = SIM_TIMESTEP * DECIMATION

# ---- Reference-trajectory schedule (FROZEN; the "reference speed" here IS the
# difficulty knob: shorter MOVE_STEPS => faster reference => harder tracking). --
HOLD_STEPS = 18   # 0.36 s held at each pose (steady-state / settling window).
MOVE_STEPS = 12   # 0.24 s min-jerk transition between consecutive poses.
MOVE_TIME = MOVE_STEPS * STEP_DT

# ---- Actuator HARDWARE (FROZEN — motor torque limit + rotor inertia). ------
# These are deliberately NOT in model.py: they bound what any gain choice can
# achieve, so the agent cannot tune the difficulty away. Calibrated so fast
# transitions partially saturate the torque and the armature limits bandwidth.
HAND_EFFORT_LIMIT = 0.5   # max actuator torque [N.m].
HAND_ARMATURE = 0.005     # reflected rotor inertia [kg.m^2] (adds sluggishness).
HAND_FRICTIONLOSS = 0.001

# Random initial hand pose each episode: a bounded uniform offset from home, so
# the controller must first REACH the opening pose from a random configuration.
INIT_POSE_NOISE = 0.15  # rad (per joint, +-).

# A hold's per-joint RMSE below this counts as "reached" (for success_rate).
SUCCESS_THRESHOLD = 0.05  # rad.

VALIDATION_METRIC = "track_rmse"  # minimize.

# Hand hardware: the actuated joints (frozen — this is the robot, not a knob).
HAND_ACTUATOR_TARGETS = (
    "right_wrist",
    "right_t-.*",
    "right_i-.*",
    "right_m-.*",
    "right_r-.*",
    "right_p-.*",
)

# Home posture (all hand joints at zero == flat/open hand). Frozen task setup.
INIT_JOINT_POS = {".*": 0.0}


# ---------------------------------------------------------------------------
# Named target hand configurations (FROZEN). 17-D joint-angle vectors given as
# {joint_name: angle_rad}; any joint omitted defaults to 0.0. All values are
# inside the joint limits. Contacts are disabled, so poses whose fingertips
# would overlap (fist, pinch) are perfectly valid reference targets.
# ---------------------------------------------------------------------------

_FINGERS = ("i", "m", "r", "p")


def _flex_all(mcp: float, pip: float, abd: float = 0.0) -> dict[str, float]:
    """Same flexion applied to every non-thumb finger."""
    out: dict[str, float] = {}
    for f in _FINGERS:
        out[f"right_{f}-mcp"] = mcp
        out[f"right_{f}-pip"] = pip
        out[f"right_{f}-abd"] = abd
    return out


POSES: dict[str, dict[str, float]] = {
    # Flat open hand: the home configuration.
    "open": {},
    # Power grasp: all fingers curled, thumb wrapped over.
    "fist": {
        **_flex_all(mcp=1.2, pip=1.4),
        "right_t-cmc": 0.4, "right_t-abd": 0.3, "right_t-mcp": 1.0, "right_t-pip": 0.9,
    },
    # Precision pinch: thumb opposed to index tip, other fingers loosely curled.
    "pinch": {
        "right_t-cmc": 0.3, "right_t-abd": 0.7, "right_t-mcp": 0.7, "right_t-pip": 0.5,
        "right_i-mcp": 0.6, "right_i-pip": 0.5,
        "right_m-mcp": 0.6, "right_m-pip": 0.6,
        "right_r-mcp": 0.7, "right_r-pip": 0.7,
        "right_p-mcp": 0.8, "right_p-pip": 0.8,
    },
    # Index point: index extended, the rest fully curled, thumb across.
    "point": {
        "right_m-mcp": 1.4, "right_m-pip": 1.5,
        "right_r-mcp": 1.4, "right_r-pip": 1.5,
        "right_p-mcp": 1.4, "right_p-pip": 1.5,
        "right_t-cmc": 0.3, "right_t-abd": 0.5, "right_t-mcp": 1.0, "right_t-pip": 0.6,
    },
    # Splayed hand: fingers straight and maximally abducted, thumb out.
    "spread": {
        "right_i-abd": 0.5, "right_m-abd": 0.45, "right_r-abd": 0.45, "right_p-abd": 0.5,
        "right_t-cmc": -0.4, "right_t-abd": 0.9,
    },
    # Tripod: thumb + index + middle pinch, ring & pinky curled away.
    "tripod": {
        "right_t-cmc": 0.3, "right_t-abd": 0.7, "right_t-mcp": 0.6, "right_t-pip": 0.4,
        "right_i-mcp": 0.5, "right_i-pip": 0.4,
        "right_m-mcp": 0.5, "right_m-pip": 0.4,
        "right_r-mcp": 1.2, "right_r-pip": 1.3,
        "right_p-mcp": 1.2, "right_p-pip": 1.3,
    },
}
POSE_NAMES = tuple(POSES.keys())
N_POSES = len(POSE_NAMES)
N_WAYPOINTS = N_POSES  # each episode visits every pose once, in a random order.

# Total control steps in one reference trajectory: hold at each of N waypoints,
# with a move between consecutive ones.
TRAJ_STEPS = N_WAYPOINTS * HOLD_STEPS + (N_WAYPOINTS - 1) * MOVE_STEPS
EPISODE_LENGTH_S = TRAJ_STEPS * STEP_DT


POSE_SCALE = 0.4  # TEMP calibration: shrink pose amplitudes toward home.


def _build_pose_matrix(joint_names: tuple[str, ...]) -> torch.Tensor:
    """(N_POSES, n_joints) pose matrix in the robot's joint order."""
    mat = torch.zeros(N_POSES, len(joint_names))
    name_to_col = {n: j for j, n in enumerate(joint_names)}
    for i, pose_name in enumerate(POSE_NAMES):
        for jn, val in POSES[pose_name].items():
            if jn not in name_to_col:
                raise KeyError(f"Pose '{pose_name}' references unknown joint '{jn}'.")
            mat[i, name_to_col[jn]] = val * POSE_SCALE
    return mat


def _build_schedule() -> dict[str, torch.Tensor]:
    """Per-step reference schedule (length TRAJ_STEPS), shared by all envs.

    For step t: which two waypoints it interpolates (`from`/`to`), the min-jerk
    blend `s` in [0, 1] and its time-derivative `sdot` [1/s], and whether the
    step is a hold.
    """
    seg_from, seg_to, seg_s, seg_sdot, is_hold = [], [], [], [], []
    for k in range(N_WAYPOINTS):
        for _ in range(HOLD_STEPS):
            seg_from.append(k); seg_to.append(k); seg_s.append(0.0)
            seg_sdot.append(0.0); is_hold.append(True)
        if k < N_WAYPOINTS - 1:
            for j in range(MOVE_STEPS):
                tau = (j + 1) / MOVE_STEPS
                s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
                dsdtau = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
                seg_from.append(k); seg_to.append(k + 1); seg_s.append(s)
                seg_sdot.append(dsdtau / MOVE_TIME); is_hold.append(False)
    return {
        "from": torch.tensor(seg_from, dtype=torch.long),
        "to": torch.tensor(seg_to, dtype=torch.long),
        "s": torch.tensor(seg_s, dtype=torch.float32),
        "sdot": torch.tensor(seg_sdot, dtype=torch.float32),
        "is_hold": torch.tensor(is_hold, dtype=torch.bool),
    }


# ---------------------------------------------------------------------------
# THE frozen command term: time-varying joint-space reference + tracking metric.
# ---------------------------------------------------------------------------

class JointTrackingCommand(CommandTerm):
    """Smooth joint-space reference sweeping a random permutation of the poses.

    Exposes ``joint_ref`` / ``joint_ref_vel`` (both in the robot's joint order)
    for observation terms, and reports ``error_joint_pos`` read straight from
    ``robot.data.joint_pos`` — the ground-truth tracking error, independent of
    the reward.
    """

    cfg: "JointTrackingCommandCfg"
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: "JointTrackingCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        n = len(self.robot.joint_names)

        self.poses = _build_pose_matrix(self.robot.joint_names).to(self.device)
        sched = _build_schedule()
        self.sched_from = sched["from"].to(self.device)
        self.sched_to = sched["to"].to(self.device)
        self.sched_s = sched["s"].to(self.device)
        self.sched_sdot = sched["sdot"].to(self.device)
        self.is_hold_schedule = sched["is_hold"].to(self.device)
        self._t_max = TRAJ_STEPS - 1

        # Per-env state.
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.waypoints = torch.zeros(self.num_envs, N_WAYPOINTS, n, device=self.device)
        self.joint_ref = torch.zeros(self.num_envs, n, device=self.device)
        self.joint_ref_vel = torch.zeros(self.num_envs, n, device=self.device)

        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["max_joint_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.joint_ref

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Fresh random permutation of the pose set for each resampled env.
        n = env_ids.shape[0]
        perm = torch.argsort(torch.rand(n, N_POSES, device=self.device), dim=1)
        self.waypoints[env_ids] = self.poses[perm][:, :N_WAYPOINTS]
        self.time_steps[env_ids] = 0
        self._compute_ref()

    def _update_command(self) -> None:
        self.time_steps = torch.clamp(self.time_steps + 1, max=self._t_max)
        self._compute_ref()

    def _compute_ref(self) -> None:
        t = self.time_steps
        idx_from = self.sched_from[t]
        idx_to = self.sched_to[t]
        s = self.sched_s[t].unsqueeze(-1)
        sdot = self.sched_sdot[t].unsqueeze(-1)
        env_ids = torch.arange(self.num_envs, device=self.device)
        w_from = self.waypoints[env_ids, idx_from]
        w_to = self.waypoints[env_ids, idx_to]
        delta = w_to - w_from
        self.joint_ref = w_from + delta * s
        self.joint_ref_vel = delta * sdot

    def _update_metrics(self) -> None:
        err = self.joint_ref - self.robot.data.joint_pos
        self.metrics["error_joint_pos"] = torch.linalg.norm(err, dim=-1)
        self.metrics["max_joint_error"] = err.abs().amax(dim=-1)


@dataclass(kw_only=True)
class JointTrackingCommandCfg(CommandTermCfg):
    entity_name: str = "robot"

    def build(self, env: ManagerBasedRlEnv) -> JointTrackingCommand:
        return JointTrackingCommand(self, env)


# ---------------------------------------------------------------------------
# Scene spec.
# ---------------------------------------------------------------------------

def get_hand_spec() -> mujoco.MjSpec:
    """Fixed-base OrcaHand (right) MjSpec, from the vendored MJCF bundle."""
    return mujoco.MjSpec.from_file(str(HAND_XML))


# ---------------------------------------------------------------------------
# Environment assembly: frozen task + agent controller.
# ---------------------------------------------------------------------------

def _robot_cfg(controller: dict) -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=dict(INIT_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        collisions=(),  # geoms are unnamed in the MJCF; use XML defaults.
        spec_fn=get_hand_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(controller["actuators"]),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


def build_env_cfg(controller: dict) -> ManagerBasedRlEnvCfg:
    """Assemble the frozen contact-free tracking task with the agent's controller.

    `controller` (from `model.build_controller()`) provides the tunable pieces:
    ``actuators`` (PD gains + action authority within the frozen torque limit),
    ``actions`` and ``observations`` and ``rewards``. Everything else is frozen.
    """
    cfg = make_lift_cube_env_cfg()

    # Scene: just the fixed hand in free space. No object, no pedestal, no floor.
    cfg.scene.terrain = None
    cfg.scene.entities = {"robot": _robot_cfg(controller)}
    cfg.scene.sensors = ()

    # Agent-defined controller.
    cfg.actions = controller["actions"]
    cfg.observations = controller["observations"]
    cfg.rewards = controller["rewards"]

    # FROZEN command = the reference generator AND the metric provider.
    cfg.commands = {
        "joint_ref": JointTrackingCommandCfg(
            resampling_time_range=(EPISODE_LENGTH_S, EPISODE_LENGTH_S),
            debug_vis=False,
        )
    }

    # FROZEN terminations: only time-out (+ NaN guard). No contact/drop term.
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=velocity_mdp.time_out, time_out=True),
        "nan_detection": TerminationTermCfg(func=env_mdp.nan_detection),
    }

    # FROZEN events: each episode reset the hand to a random pose near home.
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

    # FROZEN sim / timing. Contacts are DISABLED globally: the task is a smooth
    # articulated-tracking problem (joint limits and gravity stay active).
    cfg.sim = SimulationCfg(
        nconmax=10,
        njmax=200,  # joint-limit constraints only (contacts are disabled).
        mujoco=MujocoCfg(
            timestep=SIM_TIMESTEP,
            iterations=10,
            ls_iterations=10,
            disableflags=("contact", "multiccd"),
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

    # Enforce the frozen budget + reproducible seed + local logging.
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
# THE frozen scorer.
# ---------------------------------------------------------------------------

@torch.inference_mode()
def score_checkpoint(
    env_cfg: ManagerBasedRlEnvCfg,
    agent_cfg,
    checkpoint_path: str | Path,
    seed: int,
    num_envs: int,
) -> dict[str, float]:
    """Deterministic, seeded, many-env rollout scorer (the ground-truth metric).

    Returns:
      * ``track_rmse``  -- whole-trajectory RMS joint tracking error (rad),
                           the SELECTION metric (minimize);
      * ``hold_rmse``   -- RMS joint error restricted to the hold windows
                           (steady-state accuracy);
      * ``settle_time`` -- mean time (s) after a transition until the max joint
                           error first drops below SUCCESS_THRESHOLD;
      * ``success_rate``-- fraction of (env, hold) pairs whose end-of-hold
                           per-joint RMSE is below SUCCESS_THRESHOLD.
    All are read directly from the simulator, independent of the reward.
    """
    env_cfg = copy.deepcopy(env_cfg)
    agent_cfg = copy.deepcopy(agent_cfg)

    env_cfg.seed = seed
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False  # no obs noise at eval.

    env = ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, DEVICE)
    runner.load(
        str(checkpoint_path), load_cfg={"actor": True}, strict=True, map_location=DEVICE
    )
    policy = runner.get_inference_policy(device=DEVICE)

    command: JointTrackingCommand = env.unwrapped.command_manager.get_term("joint_ref")
    robot = env.unwrapped.scene["robot"]
    n_joints = len(robot.joint_names)
    horizon = int(env.unwrapped.max_episode_length)

    # Per-step, per-env error records (indexed by the reference clock t=0..T-1).
    sq_err = torch.zeros(TRAJ_STEPS, num_envs, device=DEVICE)   # mean sq over joints
    max_err = torch.zeros(TRAJ_STEPS, num_envs, device=DEVICE)  # max abs over joints
    filled = torch.zeros(TRAJ_STEPS, dtype=torch.bool, device=DEVICE)

    obs, _ = env.reset()
    for _ in range(horizon):
        obs, _, _, _ = env.step(policy(obs))
        t = int(command.time_steps[0].item())  # all envs share the clock at eval.
        err = command.joint_ref - robot.data.joint_pos
        sq_err[t] = err.square().mean(dim=-1)
        max_err[t] = err.abs().amax(dim=-1)
        filled[t] = True

    env.close()

    valid = filled.nonzero().flatten()
    sq_err = sq_err[valid]
    max_err = max_err[valid]
    is_hold = command.is_hold_schedule[valid]

    track_rmse = float(sq_err.mean().sqrt().item())
    hold_rmse = (
        float(sq_err[is_hold].mean().sqrt().item()) if bool(is_hold.any()) else float("nan")
    )

    # Per-hold-segment settling time and end-of-hold success, from the schedule.
    settle_times: list[float] = []
    successes: list[float] = []
    thr = SUCCESS_THRESHOLD
    valid_hold = command.is_hold_schedule[valid].tolist()
    valid_t = valid.tolist()
    seg_start = None
    for i, (t_val, hold) in enumerate(zip(valid_t, valid_hold)):
        if hold and (seg_start is None):
            seg_start = i
        at_end = hold and (i + 1 == len(valid_t) or not valid_hold[i + 1])
        if at_end and seg_start is not None:
            seg = slice(seg_start, i + 1)
            below = max_err[seg] < thr           # (seg_len, num_envs)
            reached = below.any(dim=0)
            first = torch.where(
                reached, below.float().argmax(dim=0), torch.full_like(reached, below.shape[0], dtype=torch.long)
            )
            settle_times.append(float((first.float() * STEP_DT).mean().item()))
            end_rmse = sq_err[i].sqrt()          # (num_envs,) at hold's last step
            successes.append(float((end_rmse < thr).float().mean().item()))
            seg_start = None

    return {
        "track_rmse": track_rmse,
        "hold_rmse": hold_rmse,
        "settle_time": float(sum(settle_times) / len(settle_times)) if settle_times else float("nan"),
        "success_rate": float(sum(successes) / len(successes)) if successes else float("nan"),
    }


def make_log_dir(experiment_name: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return SCRIPT_DIR / "logs" / experiment_name / stamp


# ---------------------------------------------------------------------------
# Sanity check / viewer calibration.
# ---------------------------------------------------------------------------

def _launch_viewer() -> None:
    import mujoco.viewer as viewer

    viewer.launch(get_hand_spec().compile())


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare / validate the OrcaHand tracking benchmark.")
    parser.add_argument("--viewer", action="store_true", help="Launch the hand viewer.")
    args = parser.parse_args()

    if args.viewer:
        _launch_viewer()
        return

    print(f"[prepare] device={DEVICE}")
    model_c = get_hand_spec().compile()
    print(f"[prepare] hand compiled: njnt={model_c.njnt} nq={model_c.nq}")
    print(f"[prepare] poses={POSE_NAMES}")
    print(f"[prepare] traj_steps={TRAJ_STEPS} episode_s={EPISODE_LENGTH_S:.3f} "
          f"(hold={HOLD_STEPS} move={MOVE_STEPS} steps)")

    import model  # lazy: only needed for the end-to-end sanity check.

    controller = model.build_controller()
    env_cfg = build_env_cfg(controller)
    env_cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=env_cfg, device=DEVICE, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    command = env.unwrapped.command_manager.get_term("joint_ref")
    obs = env.get_observations()
    action_dim = env.num_actions
    zero = torch.zeros((env.num_envs, action_dim), device=env.unwrapped.device)
    for _ in range(20):
        obs, rew, dones, _ = env.step(zero)
    print(f"[prepare] action_dim={action_dim} obs_groups={list(obs.keys())}")
    print(f"[prepare] actor_obs_dim={obs['policy'].shape if 'policy' in obs else [o.shape for o in obs.values()]}")
    print(f"[prepare] zero-action tracking_err(mean)={command.metrics['error_joint_pos'].mean().item():.4f}")
    print(f"[prepare] reward(mean)={rew.mean().item():.4f}  OK")
    env.close()


if __name__ == "__main__":
    main()
