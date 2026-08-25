# Orcahand In-Hand Reorientation Tuning Protocol (Autonomous)

This folder contains the material used to run an **autonomous** controller tuning on the Orcahand contact-rich in-hand reorientation task.
The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed, palm-up dexterous hand rotate a held cube to target yaw angles without dropping it, minimizing the reorientation error.

This task is autonomous.
The agent chooses every experimental change on its own evidence and never pauses for human feedback; it runs until the iteration budget in Section 5 is exhausted.

> This protocol is the autonomous counterpart of the human-in-the-loop protocol on
> `orca_inhand_tuning/exp04`. The task itself is untouched: `prepare.py`, `assets/`,
> `model.py`, `train.py` and `test.py` are byte-identical to that branch's starting
> commit, and the metric, seeds, compute budget and decision rule are unchanged.
> **The removal of the human is the only difference**, so the two campaigns are
> directly comparable.

---

## 1. The Task

### Platform

- **Orcahand v2 (right hand)**: a fixed-base dexterous hand simulated in MuJoCo via the [`mjlab`](https://github.com/mujocolab/mjlab) framework.
- 17 actuated revolute joints (1 wrist + 4 thumb + 3 on each of the four fingers), each driven by a MuJoCo position (PD) servo. The hand is welded at the wrist and mounted **palm-up**, so gravity cradles the manipulated object in the fingers.
- **Object**: a single free-floating rigid red cube resting in the palm.
- **State**: joint positions and velocities of the 17 joints, plus the cube's pose (position + orientation) and velocity.
- **Input**: joint-position targets (offsets from a cupping grasp pose) for the 17 joints, applied at 50 Hz.
- **Scored output**: the cube's measured orientation, against the goal.

### Episode

- **Type**: contact-rich **in-hand reorientation**, that consists of rotating the held cube about the vertical (palm-normal) axis to a target yaw, without dropping it.
- **Goal**: each episode the cube is respawned in the palm at a random yaw, and the policy is given a piecewise-constant schedule of target yaw angles it must rotate the cube to and hold. Because the cube is symmetric every 90 degrees, the yaw error is folded modulo 90 degrees (so the error magnitude is at most 45 degrees); target yaws are sampled within about ±34 degrees.
- **Initial condition**: the hand starts each episode in a fixed cupping **grasp pose** (with a small random jitter), holding the settled cube.
- Simulation timestep `0.005 s`, control decimation `4`, i.e. **50 Hz** control.
  Each episode is a short settle window followed by a sequence of reorientation goals.

### Baseline controller

A reinforcement-learning policy (PPO) outputs joint-position target offsets on top of the low-level PD servos, so a zero action holds the grasp. 
The baseline observation set is joint positions and velocities, the cube's relative position,quaternion and angular velocity, the target yaw, the yaw error, and the last action.
The baseline reward is a Gaussian kernel on the folded yaw error, a `keep_held` kernel on how far the cube has slipped from its resting pose, and an action-rate penalty, with an L1 yaw-error term present but inactive (weight `0.0`).

### Metric

The selection metric to minimizeis **`val_reorient_score`**:

```text
val_reorient_score = val_orient_rmse + drop_lambda * val_drop_rate + smooth_lambda * val_action_slew
```

with `drop_lambda = prepare.DROP_LAMBDA` (= 1.0) and `smooth_lambda = prepare.SMOOTH_LAMBDA` (= 0.3). Its three components:

- `val_orient_rmse`: the whole-trajectory RMS yaw error (radians), folded by the cube's 90-degree symmetry, accumulated over every scored control step;
- `val_drop_rate`: the fraction of episodes in which the cube fell out of the hand (dropped below the palm) at any point.
- `val_action_slew`: control smoothness, the mean per-step, per-joint absolute change of the deterministic policy's action over the rollout.

Three secondary metrics are reported for context but never used for selection: `val_hold_err` (yaw error restricted to the steady-state hold windows), `val_success` (fraction of goals reached within the success threshold and not dropped), and `val_settle_time` (mean seconds after a goal switch until the error first drops below the threshold). 
`val_action_slew` is also reported in rad/s.

All three components are read straight off the simulator (measured cube pose, cube height, and the policy's own actions) by `prepare.score_checkpoint`, so the metric is independent of the reward you edit in `model.py` and reshaping the reward cannot inflate it.

Selection uses the validation batch (`prepare.EVAL_NUM_ENVS` environments at `prepare.EVAL_SEED`). 
A separate held-out batch is reserved for the final report.

### Three-seed decision rule

RL training on this contact-rich task is high-variance, so the decision is never made on a single run: it is made on the mean of `val_reorient_score` over the three training seeds `{prepare.SEED} | prepare.CONFIRM_SEEDS`. 
Throughout this document, seed A = `prepare.SEED` and seeds B, C = `prepare.CONFIRM_SEEDS` in declaration order.

For each iteration, report the mean and its standard error `sem = std(ddof=1) / sqrt(3)`, then classify the candidate against the current best:

- **keep** if `mean_candidate < mean_best - sem_best`: the improvement is larger than the seed noise;
- **tie** if `|mean_candidate - mean_best| <= sem_best`: the difference is smaller than the seed noise and this protocol cannot resolve it. Record it as `tie`, **keep the incumbent**, and do not build further work on the candidate;
- **discard** if `mean_candidate > mean_best + sem_best`.

The `tie` outcome matters. 
Late-stage refinements routinely produce differences far below the noise floor, and calling those `keep` or `discard` would be recording noise as a result. 
A `tie` counts as "no new best" for the stop conditions.

---

## 2. Files

| File | Role | Editable |
|---|---|---|
| `prepare.py` | The task: the palm-up hand and the cube, the goal generator, the metric, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, the training driver, and the ground-truth scorer `score_checkpoint`. | **No** |
| `assets/` | The vendored Orcahand MJCF + meshes. | **No** |
| `model.py` | The controller: observations, rewards, action distribution. The PD gains and the action scale are imported from `prepare.py` and are frozen. | **Yes** |
| `train.py` | Single-run PPO trainer (one invocation, one run, one seed) + the `config_pars` learning setup. | **Yes** |
| `test.py` | Held-out final evaluation, for reporting only. Never used to decide. | **No** |
| `view_policy.py` | Viewing utility: live viewer, or headless mp4 of a trained policy. Used to record the per-iteration video. | **No** |
| `view_untrained.py`, `score_untrained.py` | Viewer / scorer for a zero or random policy — the task-difficulty sanity check and the metric floor. | **No** |
| `probe_actions.py`, `tune_smoothness.py` | Optional diagnostics: control-smoothness measurement, action-rate sweep. | **No** |
| `record_video.py` | Records this iteration's video: derives the output name and the seed-A checkpoint from the records, then calls `view_policy.py`. Argument-free. | **No** |

Runtime outputs: `run_s<seed>.log`, `logs/`, `checkpoints/` (all git-ignored),
and the tracked records `results.tsv`, `search_journal.md`, `videos/`,
`best_model/`.

The training seed is selected with `--seed` and is restricted to
`{prepare.SEED} | prepare.CONFIRM_SEEDS`, so seeds cannot be shopped for.

---

## 3. What Is Frozen and What Is Free

### Frozen — never change these

- `prepare.py` and everything under `assets/`. They define the palm-up hand, the cube, the grasp pose, the goal generator, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, and the scorer.
- The evaluation protocol and the metric.
- The compute budget (`TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, `MAX_ITERATIONS`), so that every run costs the same.
- The actuator hardware imported from `prepare.py`: the torque limit (`HAND_EFFORT_LIMIT`), the armature (`HAND_ARMATURE`), and the friction loss (`HAND_FRICTIONLOSS`).
- The low-level control imported from `prepare.py`: the PD gains (`HAND_KP`, `HAND_KD`) and the action scale (`HAND_ACTION_SCALE`).
- The palm-up mounting, the cube, and the grasp pose.
- `test.py`, which must stay untouched, and `train.py`'s role as a **single-run** trainer (one invocation, one run, one seed from the allowed set).
- No new packages or dependencies: use only what the project already provides.
- No loop script anywhere in the repository.
- `record_video.py`.

### Free — everything else

Everything not listed above can be changed, across `model.py` and `train.py`.

The following are a suggested starting point of the search:

In `model.py`:

- the **observation** terms and the noise added to each. The current set is `joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`, `target_yaw`, `yaw_err`, `actions`;
- the **reward** terms, their weights and their functional forms. The baseline dict holds `reorient` (Gaussian kernel on the folded yaw error, tunable `std`), `keep_held` (Gaussian kernel on cube slip from the rest pose), `action_rate` (action-rate penalty), and `reorient_reach` (L1 yaw-error penalty, which is inactive and can be enabled with a **negative** weight);
- the numeric parameters of the exploration distribution `ClampedLogStdGaussian` (`init_std`, `log_std_min`, `log_std_max`).

In `train.py`:

- the PPO hyperparameters, the actor/critic network, and the action-distribution parameters in `config_pars`.

Larger, structural changes are explicitly in scope. For example, you may:

- rewrite the reward from scratch: a different reorientation kernel or a different reach/hold/anti-drop trade-off, terms on contact or grip quality, finger-gaiting incentives, angular-velocity shaping, curriculum-like schedules, anything you can justify;
- add, remove or redesign observation terms, including new quantities you compute yourself (error derivatives, goal lookahead, observation histories, contact features);
- change the action interface: a different action term, a different offset convention, action filtering or rate limiting, as long as the effective joint-offset scale stays `HAND_ACTION_SCALE` (see the frozen list above);
- change the learning setup materially: network size and shape, the exploration schedule, learning-rate and KL schedules, PPO epochs and minibatching.

The only hard interface constraints are that `build_controller()` must keep returning a dict with the keys `actuators`, `actions`, `observations`, `rewards`, `sensors`, and that the actuator target expressions must keep covering all 17 hand joints.

Prefer changes with a realistic chance of a substantial improvement. 
Avoid tiny parameter nudges until a promising controller family has been found.

### Determinism, and variance

The evaluation is deterministic given its seed. RL training, however, carries seed-to-seed variance, and this contact-rich task is high-variance: two controllers can differ in `val_reorient_score` partly by training luck. That is what the three-seed rule in Section 1 is for.

---

## 4. Setting Up a New Experiment

Work through these steps before the first run.

1. **Choose a run tag** (e.g. `exp01`, or a date). The branch is `orca_inhand_auto/<tag>` and must not already exist; create it from the current main branch with `git checkout -b orca_inhand_auto/<tag>`.
2. **Read the in-scope files**: this `PROGRAM.md`, `prepare.py`, `model.py` and `train.py`.
3. **Initialize the records**: create `results.tsv` containing only the header row; reset `search_journal.md` so it holds no entries from previous experiments and its iteration count starts again at `0`; record at the top of the journal which concrete seed values A, B and C refer to for this experiment (read them from `prepare.py`), since the `results.tsv` column names are seed-agnostic; clear any `best_model/` and `videos/` carried over from a previous experiment.
4. **Confirm** all of the above before the first run, then begin the loop and run it to completion without pausing.

---

## 5. The Experiment Loop

One iteration is **three** training runs, one per seed:

1. Check the Git state (active branch, current commit).
2. Iteration 0 is always the baseline: run it with `model.py` and `train.py` exactly as the branch starts, with no change, so later candidates have a clear reference. 
For every later iteration, make one experimental change to `model.py` and/or `train.py`, chosen by you from the evidence in `results.tsv`, `search_journal.md` and this iteration's video, and commit it before logging the result.
3. Run the three seeds, one at a time, each to its own log (substitute the three concrete values for `<sA> <sB> <sC>`):

   ```bash
   uv run python train.py --seed <sA> > run_s<sA>.log 2>&1
   uv run python train.py --seed <sB> > run_s<sB>.log 2>&1
   uv run python train.py --seed <sC> > run_s<sC>.log 2>&1
   ```

4. Read the metrics back out, one log at a time:

   ```bash
   grep -E "train_seed|val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run_s<sA>.log
   ```

   If a grep is empty, that run crashed, and a crash at one seed invalidates the whole iteration.
5. Compute the 3-seed mean of `val_reorient_score` and its standard error (`std(ddof=1) / sqrt(3)`). Classify the iteration `keep`, `tie` or `discard` against the current best using the three-seed decision rule in Section 1.
6. Append this iteration's row to `results.tsv` (the recorder reads the iteration number and status from it).
7. **Record the video** for this iteration (Section 7).
8. Write this iteration's `search_journal.md` entry, including what the video shows.
9. When a candidate becomes the **new confirmed best**, copy its checkpoint into `best_model/` and refresh its card and video (Section 9).
10. **Write the iteration report** into `search_journal.md` (Section 6). Do not stop; do not ask for feedback.
11. Choose the next single change yourself from that report and continue from step 2, until the budget below is exhausted.

If the iteration is a `discard` or a `tie`, reset the repository to the current best kept commit before starting the next candidate.

### Stop condition

The loop runs for a **fixed budget of 21 iterations** (iteration 0, the baseline, through iteration 20), i.e. 63 training runs.
This matches the budget spent by the human-in-the-loop campaign on `orca_inhand_tuning/exp04`, so the two are compared at equal compute.
Stop when the budget is exhausted, whatever the state of the search; do not stop early because progress has stalled, and do not continue past it because it has not.
Then run the held-out evaluation once (`test.py`) on the final best model and record it.

Stop early **only** for a hard blocker that makes further runs meaningless (for example the trainer crashing identically at every seed on an unmodified baseline). Record the blocker in the journal and stop; do not improvise around a frozen file.

To inspect the hand + cube in a viewer (debugging only, needs a display, not part of the loop): `uv run python prepare.py --viewer`.

---

## 6. The Per-Iteration Report

At the end of every iteration, before choosing the next change, write into `search_journal.md`:

- **The current best model**: its `model.py` / `train.py` config (the changes relative to baseline) and its validation metrics: `reorient_score` (3-seed mean **+/- s.e.**, with the three per-seed values listed), `orient_rmse`, `hold_err`, `drop_rate`, `success_rate`, `settle_time`, plus this iteration's 3-seed mean and whether it was a keep, a tie or a discard.
- **A short behavior note**: a plain-language description of how the best policy behaves (e.g. "reorients quickly but chatters near the target", "holds the cube well but under-rotates on large targets", "drops on ~15% of episodes").
- **The videos**: the path of this iteration's video and of the current best policy's video (`best_model/policy.mp4`), and what watching this iteration's video shows about the behaviour -- the videos are the qualitative record the metric cannot convey, and reading them is now your job, not a reviewer's.
- **The next single change and why**, argued from the evidence above rather than from a hunch: which sub-metric is the current bottleneck (`orient_rmse`, `hold_err`, `drop_rate`, `action_slew`), what the video shows about it, and what you expect the change to do to it.

Then continue immediately with that change. The report replaces the human's feedback: it is the record that the choice was reasoned, and it is what makes this campaign comparable with the human-in-the-loop one.

Do not pause for approval at any point. Run exactly one change per iteration, so each result is attributable to one cause.

---

## 7. Per-Iteration Video

Every iteration, including the baseline, records a video of that iteration's policy. The videos are the qualitative record of the search: played in order, they show how the behavior changed from the default configuration to the final one, which the metric alone cannot convey.

Record it with:

```bash
uv run python record_video.py
```

Videos are stored in `videos/` as `iter_<NN>_<status>.mp4`, where `<NN>` is the iteration number and `<status>` is `baseline`, `keep` or `discard`.

The renderer replays the policy at `prepare.EVAL_SEED`, the same seed the scorer uses, so every video is directly comparable to every other one and to the scored run. 
Do not change its framing, its seed, or its episode count between iterations.

The recorder also leaves a 5x3 contact sheet at `checkpoints/video_grid.png` (git-ignored) for the behavior note.

`videos/` is tracked by Git and committed with the iteration it belongs to.

---

## 8. Logging Results

### `results.tsv`

Tab-separated, tracked by Git, one row per completed iteration (all three seeds), committed alongside the code change, with a header row:

```text
iter	commit	reorient_score	score_sem	score_seedA	score_seedB	score_seedC	orient_rmse	hold_err	drop_rate	success_rate	settle_time	action_slew	test_reorient_score	test_orient_rmse	status	video	description
```

1. `iter`: the iteration number, matching the video filename;
2. `commit`: the short Git commit hash (~7 chars);
3. `reorient_score`: the selection number: the mean over the three seeds of
   `orient_rmse + drop_lambda * drop_rate + smooth_lambda * action_slew`;
4. `score_sem`: the standard error of that mean, `std(ddof=1) / sqrt(3)`;
5. `score_seedA`, `score_seedB`, `score_seedC`: the three per-seed `val_reorient_score` values, kept so the spread behind any mean stays visible and error bars can be recomputed later. The column names are deliberately seed-agnostic so the schema survives a change of seeds; the concrete values are recorded once per experiment at the top of `search_journal.md`;
6. `orient_rmse`: the whole-trajectory folded-yaw-error component (radians), 3-seed mean;
7. `hold_err`: steady-state yaw error at the holds, 3-seed mean;
8. `drop_rate`: fraction of episodes that dropped the cube, 3-seed mean;
9. `success_rate`: fraction of goals reached within the threshold and not dropped, 3-seed mean;
10. `settle_time`: mean seconds to reorient below the threshold after a goal switch, 3-seed mean;
11. `action_slew`: the control-smoothness component, 3-seed mean;
12. `test_reorient_score`: the held-out **composite**, from `test.py` if run, otherwise `NA`;
13. `test_orient_rmse`: from `test.py` if run, otherwise `NA`;

Record the composite, not only its first term. `reorient_score = orient_rmse +
DROP_LAMBDA * drop_rate + SMOOTH_LAMBDA * action_slew`, so a held-out `orient_rmse`
is not comparable with any validation number in this file. `test.py` already prints
the composite; it was simply not being recorded.
13. `status`: `keep`, `tie` or `discard`;
14. `video`: the path of this iteration's mp4;
15. `description`: a short explanation of what the iteration changed.

All sub-metric columns are 3-seed means; only the composite score is additionally broken out per seed, because that is the number decisions are made on.

If a seed crashes with no valid result, record the iteration with `reorient_score=inf`, `orient_rmse=inf`, `test_orient_rmse=NA`, `status=discard`, and a short crash description.

### `search_journal.md`

The journal opens with the experiment's fixed setup: the run tag, and the concrete values of seeds A, B and C (`prepare.SEED` and `prepare.CONFIRM_SEEDS`).

After that it is explanatory, not a terse ledger. 
After every completed iteration write short but explicit sentences stating:

- what was changed in `model.py` / `train.py`;
- why, meaning the hypothesis behind the change;
- what happened — the three per-seed scores next to the mean and s.e., and any notable training behavior;
- what the video shows qualitatively (e.g. "turns the cube in one smooth motion but loses it on the largest targets") — this is what makes the videos readable later;
- whether the iteration was a keep, a tie or a discard. 
For a `tie`, say so explicitly: the difference was below the seed noise, so the incumbent stands;
- the reasoning that selected the next change, and what to try next.

A reader should be able to follow the reasoning of the search without inferring it from Git diffs.

---

## 9. Commits and Preserving the Best Model

### Commits

- Each non-baseline iteration is committed after the code change and before the result is recorded. Every kept non-baseline iteration must exist as a commit.
- The iteration's `results.tsv` row, `search_journal.md` entry, and `videos/iter_<NN>_*.mp4` are committed together with it.
- If an iteration is a `discard` or a `tie`, the search must not continue from that code state: reset to the best kept commit before starting the next candidate.
- Commit messages are short and descriptive, e.g. `enable reorient_reach L1 at -4` or `raise keep_held weight to 1.0`.
- The baseline may remain uncommitted if it matches the branch's starting state, but its video and records are still committed.

### `best_model/`

`logs/` and `checkpoints/` are git-ignored, so the trained network is not saved by default. 
On each new confirmed best:

- copy the final `model_<n>.pt` of its **seed-A** run (path in
  `checkpoints/last_run_s<sA>.json`) into `best_model/model.pt`, overwriting the old one, and commit it on the kept commit. Keep only the current best;
- refresh `best_model/MODEL_CARD.md` with the commit hash, the config, and the validation metrics, recording all three per-seed scores;
- render `best_model/policy.mp4` for that checkpoint:

  ```bash
  MUJOCO_GL=egl uv run python view_policy.py --render best_model/policy.mp4 --checkpoint best_model/model.pt
  ```

At convergence, make sure `best_model/` (checkpoint + card + video) is committed before halting.

---

## 10. Suggested Search Strategy

1. First find a regime that reorients the cube toward the target at all while keeping it held (low `drop_rate`). A policy that reorients well but drops often scores badly, and so does one that never turns the cube.
2. Once it reorients without dropping, push the error down: tune the reward terms (reorientation kernel width, the `keep_held` weight, the optional `reorient_reach` L1 lever, smoothness), add informative observations, and refine the PPO hyperparameters.
3. Repeat: explore materially different ideas: the reach/hold/anti-drop trade-off, the observation set, the action interface, network size, learning-rate / KL schedules, exploration; then refine only the candidates that show clear promise.
