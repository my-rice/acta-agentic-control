# Orcahand In-Hand Reorientation with PPO (Human-in-the-Loop)

An application of the "agentic AI research loop" framework to reinforcement-learning robot control with a **human in the loop**.

## Task

The right hand of Orcahand (17 joints, welded at the wrist, mounted palm-up) holds a free red cube in its fingers and must reorient it about the vertical axis to a sequence of target yaw angles, holding briefly on each, without dropping it. The policy is trained with PPO via the [`mjlab`](https://github.com/mujocolab/mjlab) framework. Full description, protocol, and rules in [PROGRAM.md](./PROGRAM.md).

Because the hand is fully actuated but the object is only held by contact, the difficulty is turning the cube accurately while keeping it cradled. The controller must be tuned (reward shaping, observations, learning) to reorient without slipping or dropping.

**Metric.** Minimize `val_reorient_score = val_orient_rmse + drop_lambda * val_drop_rate + smooth_lambda * val_action_slew` (`drop_lambda = 1.0`, `smooth_lambda = 0.3`): a composite of the whole-trajectory RMS yaw error (`val_orient_rmse`, radians, folded by the cube's 90° symmetry), a heavy penalty on dropping the cube (`val_drop_rate`, the fraction of episodes that lose the object), and a control-smoothness penalty (`val_action_slew`, the mean per-step change of the deterministic policy's action). All are read straight off the simulator (independent of the reward).
Reported alongside: `val_orient_rmse`, `val_hold_err` (steady-state accuracy at the holds), `val_drop_rate`, `val_success` (goals reached within threshold and not dropped), `val_settle_time`, and `val_action_slew` (also reported in rad/s).

## Human-in-the-loop

After each training iteration the agent:

1. reports the current best model's config and metrics plus a short note on its behavior;
2. renders an offline video of that iteration's policy into `videos/` and, on a new best, refreshes `best_model/policy.mp4` (`view_policy.py --render`) for the user to watch;
3. stops and waits for the feedback from the user, which steers the next change.

Because in-hand manipulation is high-variance, this keeps a human judging progress and directing the search each step. The protocol is in [PROGRAM.md](./PROGRAM.md).

## Files

| File | Role | Editable by the agent |
|---|---|---|
| [prepare.py](./prepare.py) | Frozen task: palm-up hand, cube, goal generator + metric, fixed constants, training driver, and the ground-truth scorer | No |
| [assets/orcahand/](./assets/orcahand/) | Vendored Orcahand MJCF + meshes | No |
| [model.py](./model.py) | The controller: observations and rewards (PD gains and action scale are frozen) | Yes |
| [train.py](./train.py) | Single-run PPO trainer + hyperparameters (`config_pars`) | Yes |
| [test.py](./test.py) | Held-out final evaluation (never used to decide) | No |
| [view_policy.py](./view_policy.py) | Interactive viewer / offline video of a trained policy | No (utility) |
| [view_untrained.py](./view_untrained.py) | Viewer / video of an untrained zero or random policy (task-difficulty sanity check) | No (utility) |
| [score_untrained.py](./score_untrained.py) | Scores a zero / random policy on the frozen metric — establishes the metric floor | No (utility) |
| [probe_actions.py](./probe_actions.py) | Measures a policy's control smoothness (action magnitude, slew, direction-reversal rate) | No (utility) |
| [tune_smoothness.py](./tune_smoothness.py) | Sweeps the action-rate reward: trains, scores, and measures chatter per setting | No (utility) |
| [PROGRAM.md](./PROGRAM.md) | The task description and the human-in-the-loop protocol the agent follows | No |

The experiment records (`results.tsv`, `search_journal.md`), the per-iteration `videos/`, and the current `best_model/` (checkpoint + card + video) are tracked by Git and committed with each experiment. The heavy runtime artefacts (`logs/`, `checkpoints/`, `run.log`) stay git-untracked.

## Setup

Requires a CUDA GPU. Dependencies (`mjlab`, `torch`+CUDA, `rsl_rl`, `mujoco`) are resolved by `uv`:

```bash
uv sync
```

Validate the task and the full wiring (compiles the palm-up hand + cube, builds the env, runs a zero-action rollout, and checks the cube stays cradled):

```bash
uv run python prepare.py
```

Inspect the hand + cube in a MuJoCo viewer (needs a display):

```bash
uv run python prepare.py --viewer
```

## Run

```bash
# One training run at one seed + evaluation on the frozen validation batch:
uv run python train.py --seed <seed> > run_s<seed>.log 2>&1
grep -E "val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run_s<seed>.log

# Record this iteration's video from the seed-A checkpoint (headless).
# <ckpt> is the "checkpoint" field of checkpoints/last_run_s<seed>.json:
MUJOCO_GL=egl uv run python view_policy.py --render videos/iter_00_baseline.mp4 --checkpoint <ckpt>

# Render the current best policy to a video (headless):
MUJOCO_GL=egl uv run python view_policy.py --render best_model/policy.mp4 --checkpoint best_model/model.pt

# Held-out evaluation of the most recent run's checkpoint (reporting only):
uv run python test.py
```
