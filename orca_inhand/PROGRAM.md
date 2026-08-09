# Orcahand In-Hand Reorientation Task with Human-in-the-Loop

This folder contains the material used to run a human-in-the-loop controller tuning on the Orcahand contact-rich in-hand reorientation task.
The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed, palm-up dexterous hand rotate a held cube to target yaw angles without dropping it, minimizing the reorientation error.

An accurate description is provided in [Orcahand_description.md](./Orcahand_description.md).

## Objective

The reference metric to minimize is the composite validation score `val_reorient_score = val_orient_rmse + drop_lambda * val_drop_rate + smooth_lambda * val_action_slew`, where `drop_lambda = prepare.DROP_LAMBDA` (= 1.0) and `smooth_lambda = prepare.SMOOTH_LAMBDA` (= 0.3). Its three components are:

- `val_orient_rmse`: the whole-trajectory RMS yaw error (radians), folded by the cube's 90 degrees symmetry, accumulated over every scored control step;
- `val_drop_rate`: the fraction of episodes in which the cube fell out of the hand at any point — dropping the object is catastrophic and heavily penalized;
- `val_action_slew`: the mean per-step change of the deterministic policy's action (control smoothness).

Three secondary metrics are reported for context but not used for selection: `val_hold_err` (yaw error restricted to the steady-state hold windows), `val_success` (fraction of goals reached within the success threshold and not dropped), and `val_settle_time` (mean seconds after a goal switch until the error first drops below the threshold). `val_action_slew` is also reported in rad/s.

The metric is computed by `prepare.score_checkpoint`, which reads the cube's physical pose straight off the simulator and compares it against the target.
It is independent of the reward you edit in `model.py`, so reshaping the reward cannot inflate it.

Because RL training on this task is high-variance, the decision is never made on a single run: it is made on the mean of `val_reorient_score` over the three training seeds `{prepare.SEED} | prepare.CONFIRM_SEEDS`.

## Folder Structure

The main files are:

- `prepare.py`
- `model.py`
- `train.py`
- `test.py`
- `view_policy.py`
- `Orcahand_description.md`

Below is the role of each file.

## `prepare.py`

The file `prepare.py` defines the task and its evaluation. It builds the palm-up hand and the cube, generates the reorientation goals, computes the metric, runs the training, and scores the resulting checkpoint, and it holds all of the fixed configuration such as the hardware, the seeds, the episode length, the control rate, and the compute budget. This file and everything under `assets/` are read-only.

## `model.py`

The file `model.py` holds the controller and is the only place where the agent shapes the hand's behavior. The agent can edit the observation set, meaning what the policy sees and how much noise is added to each term, together with the reward terms and their weights and functional forms. The PD gains and the action scale are frozen and imported from `prepare.py`, so the low-level control stays fixed on this hard task. The baseline observations and rewards are defined in the file itself.

## `train.py`

The file `train.py` runs one PPO training run at one training seed and scores the resulting checkpoint. The agent can edit its `config_pars` dictionary, which holds the PPO hyperparameters, the actor/critic network, and the action-distribution parameters. The compute budget is enforced by `prepare.py`. The training seed is selected with `--seed` and is restricted to `{prepare.SEED} | prepare.CONFIRM_SEEDS`, so seeds cannot be shopped for; `train.py` must stay a single-run trainer (one invocation, one run, one seed).

## `test.py`

The file `test.py` evaluates the most recent checkpoint on a held-out batch and is meant for final reporting only. It must never be used to decide which controller to keep, so it should be left as it is.

## `view_policy.py`

The file `view_policy.py` visualizes a trained policy, either in an interactive viewer that needs a display or as a headless offline video through the `--render` option, which the loop uses to show the best model. Its file header lists the exact commands.

## Running an Experiment

The three training seeds are **seed A** = `prepare.SEED` and **seeds B, C** = `prepare.CONFIRM_SEEDS`
in declaration order

Then launch one training run per seed, one at a time, logging each to its own file (substitute the
three values for `<sA> <sB> <sC>`):

```bash
uv run python train.py --seed <sA> > run_s<sA>.log 2>&1
uv run python train.py --seed <sB> > run_s<sB>.log 2>&1
uv run python train.py --seed <sC> > run_s<sC>.log 2>&1
```

Then read the metrics back out, one log at a time (do **not** stream the training logs into your
context):

```bash
grep -E "train_seed|val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run_s<sA>.log
grep -E "train_seed|val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run_s<sB>.log
grep -E "train_seed|val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run_s<sC>.log
```

If a grep is empty, that run crashed. A crash at one seed invalidates the iteration.

To visualize the hand + cube in a viewer (debugging only, needs a display):

```bash
uv run python prepare.py --viewer
```

## Setting Up a New Experiment

To set up a new experiment, work with the user through the following steps.

### 1. Agree on a Run Tag

Before starting a new run, agree a run tag with the user (for example `exp01`, or a date). The branch name should have the form `orca_inhand_tuning/<tag>` and must not already exist. Each new experiment should start from a fresh branch created from the current main branch.

### 2. Create the Branch

```bash
git checkout -b orca_inhand_tuning/<tag>
```

### 3. Read the In-Scope Files

Before starting, read the main files involved in the experiment:

- `Orcahand_description.md`
- `prepare.py` (cannot be modified)
- `model.py` (can be modified)
- `train.py` (can be modified)

### 4. Initialize `results.tsv`

At the beginning, create a file called `results.tsv` containing only the header row. At the same time, `search_journal.md` must be reset for the new experiment (no iteration entries from previous experiments; the iteration count starts again from `0`), and its first lines must record which concrete seed values seeds A, B and C refer to for this experiment (read them from `prepare.py`), since the `results.tsv` column names are seed-agnostic. If a `best_model/` directory carried over from a previous experiment, clear it too.

### 5. Confirm the Setup

Before launching the first run, confirm that: the run tag is agreed, the branch exists, the relevant files are read, `results.tsv` is initialized, `search_journal.md` is reset, and any old `best_model/` is cleared.

## Experiment Rules

One iteration is launched as three runs, `uv run python train.py --seed <s> > run_s<s>.log 2>&1` for each `s` in `{prepare.SEED} | prepare.CONFIRM_SEEDS`. The objective is to minimize the **3-seed mean** of the composite validation score `val_reorient_score`.

### What You Can Modify

- `model.py`: the observation set and the reward terms, their weights, and their forms;
- `train.py`: the PPO hyperparameters, the actor/critic network, and the action-distribution parameters in `config_pars`.

### What You Cannot Modify

- `prepare.py` and everything under `assets/` must not be modified.
- the evaluation protocol and the metric must not be changed.
- the compute budget must not be changed (`TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, `MAX_ITERATIONS`), so every run costs the same.
- keep the actuator target expressions covering all 17 hand joints, and keep the frozen PD gains, action scale, torque limit, armature, and friction loss imported from `prepare.py`.
- do not change the palm-up mounting, the cube, or the grasp pose (all frozen in `prepare.py`).
- no new packages or dependencies may be added.
- no loop script may be created inside the repository. `train.py` must stay a single-run trainer.

### Compute Budget, Determinism, and Variance

One run trains for the frozen budget and then scores the checkpoint on the frozen validation batch (`prepare.EVAL_NUM_ENVS` at `prepare.EVAL_SEED`). The evaluation is deterministic given its seed. RL training, however, carries seed-to-seed variance — and this contact-rich task is high variance, so two controllers can differ in `val_reorient_score` partly by training luck. This motivates the three-seed evaluation.

### First Run

The first run of a new experiment is always the baseline: `train.py` run with `model.py` and `train.py` unchanged, so future candidates have a clear reference. The baseline is measured at all three seeds, and its 3-seed mean is the first entry in `results.tsv`.

### Decision rule

A candidate is a **keep** if its 3-seed mean improves on the current best: `mean_candidate < mean_best`. Otherwise it is a **discard**.

## Tuning Strategy

Prioritize changes with a realistic chance of substantial improvement; avoid tiny nudges until a promising controller family has been found.

1. First, find a regime that reorients the cube toward the target at all while keeping it held (drop_rate low). A policy that reorients well but drops often scores badly, and so does one that never turns the cube.
2. Once it reorients without dropping, push the error down: tune the reward terms (reorientation kernel width, the `keep_held` weight, the optional `reorient_reach` L1 lever, smoothness), add informative observations, and refine the PPO hyperparameters.
3. Repeat: explore materially different ideas, then refine only the candidates that show clear promise.

Materially different directions worth trying: reward shaping (reach vs. hold vs. anti-drop trade-off), the observation set, network size, learning-rate / KL schedules, and exploration.

## Logging Results

When an iteration is completed (on all three seeds), record it as one row in `results.tsv` (tab-separated, Git-tracked, committed alongside the code change). Columns:

```text
commit	reorient_score	score_sem	score_seedA	score_seedB	score_seedC	orient_rmse	hold_err	drop_rate	success_rate	settle_time	action_slew	test_orient_rmse	status	description
```

1. `commit`: the short Git commit hash (~7 chars);
2. `reorient_score`: the selection number = mean over the three seeds of `orient_rmse + drop_lambda * drop_rate + smooth_lambda * action_slew`;
3. `score_sem`: standard error of that mean = `std(ddof=1) / sqrt(3)`;
4. `score_seedA`, `score_seedB`, `score_seedC`: the three per-seed `val_reorient_score` values, kept so the spread behind any mean stays visible and error bars can be recomputed later. The column names are deliberately seed-agnostic so the schema survives a change of seeds: seed A is always `prepare.SEED`, and seeds B and C are `prepare.CONFIRM_SEEDS` in declaration order. The concrete values are recorded once per experiment at the top of `search_journal.md`;
5. `orient_rmse`: the whole-trajectory folded-yaw-error component (radians), 3-seed mean;
6. `hold_err`: steady-state yaw error at the holds, 3-seed mean;
7. `drop_rate`: fraction of episodes that dropped the cube, 3-seed mean;
8. `success_rate`: fraction of goals reached within the threshold and not dropped, 3-seed mean;
9. `settle_time`: mean seconds to reorient below the threshold after a goal switch, 3-seed mean;
10. `action_slew`: control-smoothness component, 3-seed mean;
11. `test_orient_rmse`: from `test.py` if run, otherwise `NA`;
12. `status`: `keep` or `discard`;
13. `description`: a short explanation of what the experiment changed.

All sub-metric columns are 3-seed means; only the composite score is additionally broken out per seed, because that is the number decisions are made on.

If a seed crashes with no valid result, the iteration is recorded with `reorient_score=inf`, `orient_rmse=inf`, `test_orient_rmse=NA`, `status=discard`, and a short crash description.

## The Human-in-the-Loop Iteration

This project is not autonomous. Every iteration pauses for the user. The loop is:

1. Check the Git state (active branch, current commit).
2. If this is the first iteration of a brand-new experiment, run the baseline exactly as-is (with all three seeds).
3. For every later run, make one experimental change to `model.py` and/or `train.py` (guided by the user's latest feedback), and commit it (non-baseline runs are committed before they are logged).
4. Run the iteration: `uv run python train.py --seed <s> > run_s<s>.log 2>&1` once for each of the three seeds, reading the metric out of each log. Compute the 3-seed mean and standard error.
5. Decide keep or discard on the 3-seed mean of `val_reorient_score`: keep only if the mean improves on the current best.
6. Append a row to `results.tsv` and an entry to `search_journal.md`.
7. When a candidate becomes the new confirmed best, copy its checkpoint into `best_model/`, refresh the model card, and render its video (see Preserving the Best Model).
8. Present the current best model to the user and STOP (see below).
9. Wait for the user's feedback, then use it to choose the next change and continue from step 3.

### Presenting the Best Model (the human-in-the-loop step)

At the end of every iteration, before doing anything else, post to the user:

- **The current best model**: its `model.py` / `train.py` config (the changes relative to baseline) and its validation metrics: `reorient_score` (3-seed mean **+/- s.e.**, with the three per-seed values listed), `orient_rmse`, `hold_err`, `drop_rate`, `success_rate`, `settle_time`, plus this iteration's 3-seed mean and whether it was kept or discarded.
- **A short behavior note**: a plain-language description of how the best policy behaves (e.g. "reorients quickly but chatters near the target", "holds the cube well but under-rotates on large targets", "drops on ~15% of episodes").
- **A rendered video** of the current best policy, produced headless with
  `MUJOCO_GL=egl uv run python view_policy.py --render best_model/policy.mp4 --checkpoint best_model/model.pt`
  (tell the user the path so they can watch it).
- **A concrete suggestion** for what to try next, and then **an explicit request for the user's feedback**.

Then **stop and wait**. The user replies with simple, high-level feedback (for example: "it's dropping too much, prioritize keeping it held", "try stiffer fingers", "reorientation looks good, reduce the chatter", "explore more"). Translate that feedback into the next single experimental change. Do not run another training iteration until the user has responded.

Never batch several iterations without pausing, and never continue past the presentation step on your own initiative.

## Commit Rules

Each non-baseline experiment is committed after the code change and before the run result is recorded. If a run is `keep`, its controller code must exist as a Git commit. If a run is `discard`, reset the repository to the best kept commit before starting the next candidate (the search must not continue from a discarded state). Commit messages should be short and descriptive (e.g. `enable reorient_reach L1 at -4`, `raise keep_held weight to 1.0`). The baseline run may remain uncommitted if it matches the branch's starting state.

## Preserving the Best Model

Checkpoints live under `logs/`/`checkpoints/`, which are git-ignored. To keep the final policy, mirror the best one into the tracked `best_model/` directory:

- On each **new confirmed best**, copy the final `model_<n>.pt` of its seed-A run into `best_model/model.pt`, overwriting the old one, and commit it on the kept commit. Keep only the current best. Each run writes both `checkpoints/last_run.json` (most recent run) and `checkpoints/last_run_s<seed>.json` (per seed), so use `last_run_s<sA>.json` to find the right checkpoint regardless of which seed ran last. Record all three per-seed scores in the model card.
- Refresh `best_model/MODEL_CARD.md` with the commit hash, config, and validation metrics.
- Render `best_model/policy.mp4` for that checkpoint (the video shown to the user).
- At convergence, ensure `best_model/` (checkpoint + card + video) is committed before halting.

## Search Journal Rules

`search_journal.md` opens with the experiment's fixed setup: the run tag, and the concrete values of seeds A, B and C (`prepare.SEED` and `prepare.CONFIRM_SEEDS`).

After that it should be explanatory: after every completed iteration, write short but explicit sentences stating what was changed, why (the hypothesis), what happened (the scores, their mean and s.e., and any notable training behavior), whether it was kept or discarded, the user's feedback for that iteration, and what the next step should be. Always report the three per-seed numbers next to the mean. The journal should make the reasoning of the search loop clear without having to infer it from Git diffs.

## AI Agent Rules

If an AI agent runs the loop, it should:

- read `PROGRAM.md` before starting;
- treat `prepare.py` and everything under `assets/` as read-only;
- modify only `model.py` and `train.py`; keep `train.py` a single-run trainer and create no loop scripts;
- do not add dependencies or change the metric, the compute budget, or the frozen task/hardware;
- use `val_reorient_score` (not the test metric) to decide keep/discard;
- train every iteration at all three seeds in `{prepare.SEED} | prepare.CONFIRM_SEEDS`;
- update `results.tsv` and `search_journal.md` after each completed run;
- create Git commits for non-baseline experiments; ensure every kept run corresponds to a commit;
- after a new confirmed best, copy its checkpoint into `best_model/`, refresh the card, and render the video;
- after a discarded run, reset back to the best kept commit before continuing;
- **at the end of every iteration, present the best model (config + metrics + behavior note + rendered video) and STOP for the user's feedback before making the next change.** This is a human-in-the-loop project: never run consecutive iterations without pausing for the user.
