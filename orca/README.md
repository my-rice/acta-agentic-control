# Orcahand Joint-Space Tracking with PPO

An application of the "agentic AI research loop" framework to reinforcement-learning robot control.

## Task

The right **Orcahand** (17 joints, welded at the wrist, contacts disabled) must track a time-varying joint-space reference that sweeps, with smooth (min-jerk) transitions, through a random permutation of a fixed set of named hand poses (`open`, `fist`, and a finger-count series `point`/`one`, `two`, `three`, `four`, `five`), starting from a random pose and holding briefly on each target. The policy is trained with PPO via the [`mjlab`](https://github.com/mujocolab/mjlab) framework. Full description, protocol, and rules in [PROGRAM.md](./PROGRAM.md).

Because the hand is fully actuated, the difficulty is tracking them smoothly. The controller must be tuned (gains, reward shaping, learning) to reach tightly.

**Metric.** Minimize `val_track_score = val_track_rmse + lambda * val_hold_vel_rmse`: a composite of the whole-trajectory RMS joint-position tracking error (`val_track_rmse`, radians) and a steady-state smoothness term (`val_hold_vel_rmse`, RMS joint velocity during the holds, rad/s). Both are read straight off the simulator (independent of the reward). The smoothness term penalizes the oscillation. 
Reported alongside: `val_track_rmse`, `val_hold_rmse` (steady-state accuracy at the holds), `val_hold_vel_rmse`, `val_settle_time`, and `val_success` (fraction of held poses reached within a threshold).

Because RL training carries seed-to-seed variance, every candidate is trained at three fixed training seeds and selected on the 3-seed mean, with differences smaller than the standard error recorded as ties rather than as keeps or discards.

## Files

| File | Role | Editable by the agent |
|---|---|---|
| [prepare.py](./prepare.py) | Frozen task: robot, poses, reference generator + metric, fixed constants, training driver, and the ground-truth scorer | No |
| [assets/orcahand/](./assets/orcahand/) | Vendored Orcahand MJCF + meshes | No |
| [model.py](./model.py) | The controller: PD gains, action scale, observations, rewards | Yes |
| [train.py](./train.py) | Single-run PPO trainer + hyperparameters (`config_pars`) | Yes |
| [test.py](./test.py) | Held-out final evaluation (never used to decide) | No |
| [view_policy.py](./view_policy.py) | Interactive viewer / offline video of a trained policy | No (utility) |
| [view_reference.py](./view_reference.py) | Viewer of the target pose sweep, no policy involved | No (utility) |
| [PROGRAM.md](./PROGRAM.md) | The task description and the autonomous-loop protocol the agent follows | — |

The experiment records (`results.tsv`, `search_journal.md`), the per-iteration `videos/`, and the current `best_model/` are tracked by Git and committed with each experiment. The heavy runtime artefacts (`logs/`, `checkpoints/`, `run_s<seed>.log`) stay git-untracked.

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
# One training run at one seed + evaluation on the frozen validation batch.
# One iteration = one run per seed in {prepare.SEED} | prepare.CONFIRM_SEEDS:
uv run python train.py --seed <seed> > run_s<seed>.log 2>&1
grep -E "train_seed|val_track_score|val_track_rmse|val_success" run_s<seed>.log

# Record this iteration's video from the seed-A checkpoint (headless).
# <ckpt> is the "checkpoint" field of checkpoints/last_run_s<seed>.json:
MUJOCO_GL=egl uv run python view_policy.py --render videos/iter_00_baseline.mp4 --checkpoint <ckpt>

# Held-out evaluation of the most recent run's checkpoint (reporting only):
uv run python test.py
```
