# OrcaHand Joint-Space Tracking with PPO

An application of the "agentic AI research loop" framework to reinforcement-learning robot control.

## Task

The right **OrcaHand** (17 joints, welded at the wrist, **contacts disabled**)
must track a time-varying joint-space reference that sweeps, with smooth
(min-jerk) transitions, through a random permutation of a fixed set of named
hand poses (`open`, `fist`, `pinch`, `point`, `spread`, `tripod`), starting from
a random pose and holding briefly on each target. The policy is trained with PPO
via the [`mjlab`](https://github.com/mujocolab/mjlab) framework. Full description
in [OrcaHand_description.md](./OrcaHand_description.md).

Because the hand is fully actuated, the difficulty is not reaching a static pose
but **tracking the fast transitions under a frozen torque limit and armature**:
a naive fixed-gain PD lags and overshoots, and the controller must be tuned
(gains, reward, learning) to track them tightly.

**Metric.** Minimize `val_track_rmse`, the whole-trajectory RMS joint-position
tracking error (radians) over a deterministic, fixed-seed validation batch,
read straight off the simulator (independent of the reward). Reported alongside:
`val_hold_rmse` (steady-state accuracy at the holds), `val_settle_time`, and
`val_success` (fraction of held poses reached within a threshold).

## Files

| File | Role | Editable by the agent |
|---|---|---|
| [prepare.py](./prepare.py) | Frozen task: robot, poses, reference generator + metric, fixed constants, training driver, and the ground-truth scorer | No |
| [assets/orcahand/](./assets/orcahand/) | Vendored OrcaHand MJCF + meshes | No |
| [model.py](./model.py) | The controller: PD gains, action scale, observations, rewards | Yes |
| [train.py](./train.py) | Single-run PPO trainer + hyperparameters (`config_pars`) | Yes |
| [test.py](./test.py) | Held-out final evaluation (never used to decide) | No |
| [PROGRAM.md](./PROGRAM.md) | The autonomous-loop protocol the agent follows | — |

Runtime artefacts (`results.tsv`, `search_journal.md`, `logs/`, `checkpoints/`)
are git-untracked.

## Setup

Requires a CUDA GPU. Dependencies (`mjlab`, `torch`+CUDA, `rsl_rl`, `mujoco`) are
resolved by `uv`:

```bash
uv sync
```

Validate the task and the full wiring (compiles the hand, builds the env, runs a
short zero-action rollout, and prints the reference schedule):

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
grep -E "val_track_rmse|val_success" run.log

# Held-out evaluation of the most recent run's checkpoint (reporting only):
uv run python test.py
```
