# Orcahand Joint-Space Tracking with PPO

An application of the "agentic AI research loop" framework to reinforcement-learning robot control.

## Task

The right **Orcahand** (17 joints, welded at the wrist, contacts disabled) must track a time-varying joint-space reference that sweeps, with smooth (min-jerk) transitions, through a random permutation of a fixed set of named hand poses (`open`, `fist`, and a finger-count series `point`/`one`, `two`, `three`, `four`, `five`), starting from a random pose and holding briefly on each target. The policy is trained with PPO via the [`mjlab`](https://github.com/mujocolab/mjlab) framework. Full description in [Orcahand_description.md](./Orcahand_description.md).

Because the hand is fully actuated, the difficulty is tracking them smoothly. The controller must be tuned (gains, reward shaping, learning) to reach tightly.

**Metric.** Minimize `val_track_score = val_track_rmse + lambda * val_hold_vel_rmse`: a composite of the whole-trajectory RMS joint-position tracking error (`val_track_rmse`, radians) and a steady-state smoothness term (`val_hold_vel_rmse`, RMS joint velocity during the holds, rad/s). Both are read straight off the simulator (independent of the reward). The smoothness term penalizes the oscillation. 
Reported alongside: `val_track_rmse`, `val_hold_rmse` (steady-state accuracy at the holds), `val_hold_vel_rmse`, `val_settle_time`, and `val_success` (fraction of held poses reached within a threshold).

## Files

| File | Role | Editable by the agent |
|---|---|---|
| [prepare.py](./prepare.py) | Frozen task: robot, poses, reference generator + metric, fixed constants, training driver, and the ground-truth scorer | No |
| [assets/orcahand/](./assets/orcahand/) | Vendored Orcahand MJCF + meshes | No |
| [model.py](./model.py) | The controller: PD gains, action scale, observations, rewards | Yes |
| [train.py](./train.py) | Single-run PPO trainer + hyperparameters (`config_pars`) | Yes |
| [test.py](./test.py) | Held-out final evaluation (never used to decide) | No |
| [PROGRAM.md](./PROGRAM.md) | The autonomous-loop protocol the agent follows | — |

The experiment records (`results.tsv`, `search_journal.md`) are tracked by Git and committed with each experiment. The heavy runtime artefacts (`logs/`, `checkpoints/`, `run.log`) stay git-untracked.

## Setup

Requires a CUDA GPU. Dependencies (`mjlab`, `torch`+CUDA, `rsl_rl`, `mujoco`) are resolved by `uv`:

```bash
uv sync
```

Validate the task and the full wiring (compiles the hand, builds the env, runs a short zero-action rollout, and prints the reference schedule):

```bash
uv run python prepare.py
```

Inspect the hand in a MuJoCo viewer (needs a display):

```bash
uv run python prepare.py --viewer
```

## Run

```bash
# One training run + evaluation on the frozen validation batch:
uv run python train.py > run.log 2>&1
grep -E "val_track_score|val_track_rmse|val_success" run.log

# Held-out evaluation of the most recent run's checkpoint (reporting only):
uv run python test.py
```
