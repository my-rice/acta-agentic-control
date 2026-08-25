# Orcahand Joint-Tracking Tuning Protocol

This folder contains the material used to run automated controller tuning on the Orcahand contact-free joint-tracking task. 
The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed-base dexterous hand track a time-varying joint-space reference sweeping through a set of named hand poses, minimizing the whole-trajectory tracking error.

---

## 1. The Task

### Platform

- **Orcahand v2 (right hand)**: a fixed-base dexterous hand simulated in MuJoCo via the [`mjlab`](https://github.com/mujocolab/mjlab) framework.
- 17 actuated revolute joints (1 wrist + 4 thumb + 3 on each of the four fingers), each driven by a MuJoCo position (PD) servo. The hand is welded at the wrist: no arm, no floating base, no object. Contacts are globally disabled, so the dynamics are a smooth articulated tree under gravity.
- **State**: joint positions and velocities of the 17 joints.
- **Input**: joint-position targets (offsets from home) for the 17 joints applied at 50 Hz.
- **Scored output**: measured joint positions of the 17 joints, against the reference.

### Episode

- **Type**: contact-free joint-space tracking of a time-varying reference.
- **Reference**: each episode sweeps, with smooth min-jerk transitions, through a random permutation of a fixed set of named hand poses, holding briefly at each before moving to the next.
- **Named poses** (17-D joint-angle vectors, frozen): `open` (flat hand / home), `fist`, and a finger-count series: `one` (index finger only, also readable as a `point` gesture), `two`, `three`, `four`, `five` (all four fingers up with the thumb splayed out).
- **Initial condition**: the hand starts each episode from a random pose near the home configuration.
- Simulation timestep `0.004 s`, control decimation `5`, i.e. **50 Hz** control.
  Episode length is one full pose sweep (a short hold at each pose plus a min-jerk transition between consecutive poses).

### Baseline controller

A reinforcement-learning policy (PPO) outputs joint-position targets on top of the low-level PD servos. The baseline observation set is measured joint positions and velocities, the reference position and velocity, the tracking error, and the last action. The baseline reward is a Gaussian kernel on the position tracking error plus an action-rate penalty, with an L1 position term and a velocity-tracking kernel present but inactive (weight `0.0`).

### Metric

The selection metric to minimize is **`val_track_score`**:

```text
val_track_score = val_track_rmse + lambda * val_hold_vel_rmse,   lambda = prepare.HOLD_VEL_LAMBDA = 0.015
```

- `val_track_rmse`: the whole-trajectory RMS joint-position tracking error (radians), accumulated over every control step of the validation batch;
- `val_hold_vel_rmse`: a steady-state smoothness term, the RMS joint velocity (rad/s) during the hold windows. At a hold the reference is static, so any joint motion is unwanted; this penalizes the oscillation and chatter that a pure position RMSE does not capture.

Three secondary metrics are reported for context but never used for selection: `val_hold_rmse` (tracking RMSE restricted to the hold windows), `val_settle_time` (mean seconds after a transition until the error first drops below the success threshold), and `val_success` (fraction of held poses reached within the threshold).

The metric is computed by `prepare.score_checkpoint`, which reads the physical joint positions and velocities straight off the simulator and compares them against the reference. It is independent of the reward you edit in `model.py`, so reshaping the reward cannot inflate it.

Selection uses the validation batch (`prepare.EVAL_NUM_ENVS` environments at `prepare.EVAL_SEED`). 
A separate held-out batch is reserved for the final report.

### Three-seed decision rule

The evaluation is deterministic given its seed, but RL **training** is not: two controllers can differ in `val_track_score` partly by training luck. 
So the decision is never made on a single run. 
It is made on the **mean of `val_track_score` over the three training seeds** `{prepare.SEED} | prepare.CONFIRM_SEEDS`. 
Throughout this document, **seed A** = `prepare.SEED` and **seeds B, C** = `prepare.CONFIRM_SEEDS` in declaration order.

For each iteration, report the mean and its standard error `sem = std(ddof=1) / sqrt(3)`, then classify the candidate against the current best:

- **keep** if `mean_candidate < mean_best - sem_best`: the improvement is larger than the seed noise;
- **tie** if `|mean_candidate - mean_best| <= sem_best`: the difference is smaller than the seed noise and this protocol cannot resolve it. Record it as `tie`, **keep the incumbent**, and do not build further work on the candidate;
- **discard** if `mean_candidate > mean_best + sem_best`.

The `tie` outcome matters. On this task most of the seed variance sits in `hold_vel_rmse` while `track_rmse` is nearly seed-invariant, so late-stage refinements routinely produce differences far below the noise floor. Calling those `keep` or `discard` would be recording noise as a result. A `tie` counts as "no new best" for the stop conditions in Section 10.

---

## 2. Files

| File | Role | Editable |
|---|---|---|
| `prepare.py` | The task: model compilation, the named poses and reference generator, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, the training driver, and the ground-truth scorer `score_checkpoint`. | **No** |
| `assets/` | The vendored Orcahand MJCF + meshes. | **No** |
| `model.py` | The controller: PD gains, action scale, observations, rewards, action distribution. | **Yes** |
| `train.py` | Single-run PPO trainer (one invocation, one run, one seed) + the `config_pars` learning setup. | **Yes** |
| `test.py` | Held-out final evaluation, for reporting only. Never used to decide. | **No** |
| `view_policy.py` | Viewing utility: live viewer, or headless mp4 of a trained policy. Used to record the per-iteration video. | **No** |
| `view_reference.py` | Plays the target pose sweep with no policy involved (debugging). | **No** |

Runtime outputs: `run_s<seed>.log`, `logs/`, `checkpoints/` (all git-ignored), and the
tracked records `results.tsv`, `search_journal.md`, `videos/`, `best_model/`.

The training seed is selected with `--seed` and is restricted to `{prepare.SEED} | prepare.CONFIRM_SEEDS`, so seeds cannot be shopped for. 
Each run writes both `checkpoints/last_run.json` (the most recent run) and `checkpoints/last_run_s<seed>.json` (per seed).

---

## 3. What can and cannot be changed

### Frozen — never change these

- `prepare.py` and everything under `assets/`. They define the robot, the poses, the reference generator, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, and the scorer.
- The evaluation protocol and the metric.
- The compute budget (`TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, `MAX_ITERATIONS`), so that every run costs the same.
- The actuator hardware imported from `prepare.py`: the torque limit (`HAND_EFFORT_LIMIT`), the armature (`HAND_ARMATURE`), and the friction loss (`HAND_FRICTIONLOSS`).
- `test.py`, which must stay untouched, and `train.py`'s role as a **single-run** trainer (one invocation, one run, one seed from the allowed set). The `--seed` argument and the allowed-seed check must stay as they are.
- No new packages or dependencies: use only what the project already provides.
- No loop script anywhere in the repository.

### Free — everything else

Everything not listed above can be changed: `model.py` and `train.py`.

The following are a suggested starting point:

In `model.py`:

- `HAND_KP`, `HAND_KD`: the PD proportional and derivative gains;
- `HAND_ACTION_SCALE`: the multiplier on the policy's raw output, i.e. how far each joint moves from home per unit of action (the scaled output is added to the home pose to form the joint target);
- the **observation** terms and the noise added to each. 
The current set is `joint_pos`, `joint_vel`, `ref_pos`, `ref_vel`, `track_err`, `actions`;
- the **reward** terms, their weights and their functional forms. 
  The baseline dict holds `track_pos` (Gaussian kernel on position error, tunable `std`), `action_rate` (action-rate penalty), `track_reach` (L1 position penalty, inactive: enable with a negative weight), and `track_vel` (Gaussian kernel on velocity error, inactive: enable with a **positive** weight);
- the numeric parameters of the exploration distribution `ClampedLogStdGaussian` (`init_std`, `log_std_min`, `log_std_max`).

In `train.py`:

- the PPO hyperparameters, the actor/critic network, and the action-distribution parameters in `config_pars`.

Larger, structural changes are explicitly in scope. For example, you may:

- rewrite the reward from scratch: different error shaping, per-joint or per-phase weighting, terms keyed on the reference velocity or on the phase of the sweep, curriculum-like schedules, anything you can justify;
- add, remove or redesign observation terms, including new quantities you compute yourself (reference lookahead, error derivatives, phase encodings, observation histories);
- change the action interface: a different action term, a different offset convention, action filtering or rate limiting;
- change the learning setup materially: network size and shape, the exploration schedule, learning-rate and KL schedules, PPO epochs and minibatching.

The only hard interface constraint is that `build_controller()` must keep returning a dict with the keys `actuators`, `actions`, `observations`, `rewards`, `sensors`, because `prepare.build_env_cfg` consumes exactly those, and the actuator target expressions must keep covering all 17 hand joints.

Prefer changes with a realistic chance of a substantial improvement. 
Avoid tiny parameter nudges until a promising controller family has been found.

### Compute budget, determinism, and variance

One run trains for the frozen budget (`prepare.MAX_ITERATIONS` iterations over `prepare.TRAIN_NUM_ENVS` environments) and then scores the resulting checkpoint on the frozen validation batch. Reaching the iteration budget is the normal stopping condition, not a failure. 
Because one iteration is three runs, one per seed, each iteration costs three times the frozen budget and every iteration costs the same.

Evaluation is deterministic given its seed (contacts disabled, no observation noise at eval, mean-action policy). 
RL training carries seed-to-seed variance, which is what the three-seed decision rule in Section 1 handles.

---

## 4. Setting Up a New Experiment

Work through these steps with the user.

1. **Agree a run tag** (e.g. `exp01`, or a date). The branch is `orca_tracking_tuning/<tag>` and must not already exist; create it from the current main branch with `git checkout -b orca_tracking_tuning/<tag>`.
2. **Read the in-scope files**: this `PROGRAM.md`, `prepare.py`, `model.py` and `train.py`.
3. **Initialize the records**: create `results.tsv` containing only the header row; reset `search_journal.md` so it holds no entries from previous experiments and its iteration count starts again at `0`; record at the top of the journal which concrete seed values A, B and C refer to for this experiment (read them from `prepare.py`), since the `results.tsv` column names are seed-agnostic; clear any `best_model/` and `videos/` carried over from a previous experiment.
4. **Confirm** all of the above before the first run.

---

## 5. The Experiment Loop

One iteration is **three** training runs, one per seed:

1. Check the Git state (active branch, current commit).
2. **Iteration 0 is always the baseline**: run it with `model.py` and `train.py` exactly as the branch starts, with no change, so later candidates have a clear reference. For every later iteration, make **one** experimental change to `model.py` and/or `train.py` and commit it before logging the result.
3. Run the three seeds, one at a time, each to its own log (substitute the three concrete values for `<sA> <sB> <sC>`):

   ```bash
   uv run python train.py --seed <sA> > run_s<sA>.log 2>&1
   uv run python train.py --seed <sB> > run_s<sB>.log 2>&1
   uv run python train.py --seed <sC> > run_s<sC>.log 2>&1
   ```

4. Read the metrics back out, one log at a time. Do not stream the training logs into your context:

   ```bash
   grep -E "train_seed|val_track_score|val_track_rmse|val_success" run_s<sA>.log
   ```

   If a grep is empty, that run crashed, and a crash at one seed invalidates the whole iteration.
5. Compute the 3-seed mean of `val_track_score` and its standard error (`std(ddof=1) / sqrt(3)`). Classify the iteration `keep`, `tie` or `discard` against the current best using the three-seed decision rule in Section 1.
6. **Record the video** for this iteration (Section 6).
7. Append a row to `results.tsv` and an entry to `search_journal.md`.
8. Optionally run `test.py` to monitor `test_track_rmse` and record it, but never use it to decide.
9. When a candidate becomes the **new best**, copy its checkpoint into `best_model/` and refresh its card (Section 8).
10. If the iteration is a `discard` or a `tie`, reset the repository to the current best kept commit before starting the next candidate.
11. Continue with the next iteration unless a real blocker requires a decision from the user.

To inspect the hand in a viewer (debugging only, needs a display, not part of the loop): `uv run python prepare.py --viewer`.

---

## 6. Per-Iteration Video

Every iteration, including the baseline, records a video of that iteration's policy. 
The videos are the qualitative record of the search: played in order, they show how the behavior changed from the default configuration to the final one, which the metric alone cannot convey.

Render the **seed-A** checkpoint of the iteration, so the videos are comparable across iterations. 
Read the checkpoint path out of `checkpoints/last_run_s<sA>.json` rather than relying on which seed happened to run last:

```bash
# <ckpt> is the "checkpoint" field of checkpoints/last_run_s<sA>.json
MUJOCO_GL=egl uv run python view_policy.py --render videos/iter_<NN>_<status>.mp4 --checkpoint <ckpt>
```

- `<NN>` is the iteration number, matching the row in `results.tsv`;
- `<status>` is `baseline` for iteration 0, otherwise `keep`, `tie` or `discard`.

So the sequence looks like `videos/iter_00_baseline.mp4`, `videos/iter_01_discard.mp4`, `videos/iter_02_keep.mp4`, and so on.

The renderer replays the policy at `prepare.EVAL_SEED`, the same seed the scorer uses, so every video is directly comparable to every other one and to the scored run. 
Do not change its framing, its seed, or its episode count between iterations.

`videos/` is tracked by Git and committed with the iteration it belongs to.

---

## 7. Logging Results

### `results.tsv`

Tab-separated (not comma-separated), tracked by Git, one row per completed iteration, with a header row:

```text
iter	commit	track_score	score_sem	score_seedA	score_seedB	score_seedC	track_rmse	hold_rmse	hold_vel_rmse	settle_time	success_rate	test_track_score	test_track_rmse	status	video	description
```

1. `iter`: the iteration number, matching the video filename;
2. `commit`: the short Git commit hash (~7 chars);
3. `track_score`: the selection number, the mean over the three seeds of `track_rmse + lambda * hold_vel_rmse` (minimize);
4. `score_sem`: the standard error of that mean, `std(ddof=1) / sqrt(3)`;
5. `score_seedA`, `score_seedB`, `score_seedC`: the three per-seed `val_track_score` values, kept so the spread behind any mean stays visible and error bars can be recomputed later. The column names are deliberately seed-agnostic so the schema survives a change of seeds; the concrete values are recorded once per experiment at the top of `search_journal.md`;
6. `track_rmse`: the whole-trajectory position-tracking RMSE component (radians), 3-seed mean;
7. `hold_rmse`: steady-state tracking RMSE at the holds, 3-seed mean (report);
8. `hold_vel_rmse`: steady-state smoothness component (RMS joint velocity at the holds, rad/s), 3-seed mean;
9. `settle_time`: mean seconds to settle below the threshold after a move, 3-seed mean (report);
10. `success_rate`: fraction of held poses reached within the threshold, 3-seed mean (report);
11. `test_track_score`: the held-out **composite**, from `test.py` if run, otherwise `NA`;
12. `test_track_rmse`: from `test.py` if run, otherwise `NA`;

Record the composite, not only its first term. `track_score = track_rmse +
HOLD_VEL_LAMBDA * hold_vel_rmse`, so a held-out `track_rmse` is not comparable with
any validation number in this file, and the composite cannot be reconstructed from
it afterwards.
12. `status`: `keep`, `tie` or `discard`;
13. `video`: the path of this iteration's mp4;
14. `description`: a short explanation of what the iteration changed.

All sub-metric columns are 3-seed means; only the composite score is additionally broken out per seed, because that is the number decisions are made on.

If a seed crashes with no valid result, record the iteration with `track_score=inf`, `track_rmse=inf`, `test_track_rmse=NA`, `status=discard`, and a short crash description.

### `search_journal.md`

The journal opens with the experiment's fixed setup: the run tag, and the concrete values of seeds A, B and C (`prepare.SEED` and `prepare.CONFIRM_SEEDS`).

After that it is explanatory, not a terse ledger. 
After every completed iteration write short but explicit sentences stating:

- what was changed in `model.py` / `train.py`;
- why, meaning the hypothesis behind the change;
- what happened: the three per-seed scores next to the mean and s.e., and any notable training behavior;
- what the video shows qualitatively (e.g. "reaches the poses crisply but the
  ring finger buzzes during the holds"): this is what makes the videos readable
  later;
- whether the iteration was a keep, a tie or a discard, and what to try next. For a `tie`, say so explicitly: the difference was below the seed noise, so the incumbent stands.

A reader should be able to follow the reasoning of the search without inferring it from Git diffs.

---

## 8. Commits and Preserving the Best Model

### Commits

- Each non-baseline iteration is committed after the code change and before the result is recorded. Every kept non-baseline iteration must exist as a commit.
- The iteration's `results.tsv` row, `search_journal.md` entry, and `videos/iter_<NN>_*.mp4` are committed together with it.
- If an iteration is a `discard` or a `tie`, the search must not continue from that code state: reset to the best kept commit before starting the next candidate.
- Commit messages are short and descriptive, e.g. `raise HAND_KP to 8` or `widen tracking-kernel std`.
- The baseline may remain uncommitted if it matches the branch's starting state, but its video and records are still committed.

### `best_model/`

`logs/` and `checkpoints/` are git-ignored, so the trained network is not saved by default. 
On each new best, copy the final `model_<n>.pt` of its **seed-A** run (the checkpoint the scorer evaluated; its path is in `checkpoints/last_run_s<sA>.json`) into `best_model/`, overwriting the old one, and commit it on the kept commit. Keep only the current best. 
Refresh `best_model/MODEL_CARD.md` with the commit hash, the config, and the validation metrics, recording all three per-seed scores next to the mean and s.e.
At convergence, make sure `best_model/` is committed before halting.

---

## 9. Suggested Search Strategy

1. First find a regime that reaches and tracks the poses at all.
2. Once the hand tracks, push the transient error down: adjust the controller gains (`HAND_KP` / `HAND_KD`), add feedforward-friendly observations, tune the reward terms, and refine the PPO hyperparameters.
3. Repeat: explore materially different ideas: reward shaping, the observation set, PD gains, network size, learning-rate / KL schedules, exploration; then refine only the candidates that show clear promise.

---

## 10. Autonomous Operation

This benchmark runs autonomously: continue without stopping unless a real blocker requires a decision from the user.

### Permissions the loop requires

Request this whole set **once, up front**, before the first run:

- **Edit** freely: `model.py`, `train.py`, `results.tsv`, `search_journal.md`, `videos/`, `best_model/`.
- **Never edit**: `prepare.py`, everything under `assets/`, `test.py`, `view_policy.py`. 
If the harness supports deny rules, denying edits to these is recommended as a hard guard.
- **Run shell commands**: the training command (`uv run python train.py --seed <s> > run_s<s>.log 2>&1`), the video render (`MUJOCO_GL=egl uv run python view_policy.py --render ...`), reading the logs (`grep`, `tail` on `run_s<s>.log`), and git (`add`, `commit`, `checkout`, `reset`, `status`, `log`).
- **No network access or package installation is needed**: the environment is fully provisioned.

### Stop conditions

Halt the loop and write a convergence summary to `search_journal.md` when the **first** of these is met:

- **20 iterations** total (hard cap), counting logged iterations (rows in `results.tsv`).
- **5 consecutive iterations with no new best**, counting both `discard` and `tie` outcomes.
