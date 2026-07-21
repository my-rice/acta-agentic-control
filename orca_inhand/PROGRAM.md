# Orcahand In-Hand Reorientation Task (Human-in-the-Loop)

This folder contains the material used to run **human-in-the-loop** controller tuning on the Orcahand contact-rich in-hand reorientation task.
The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed, palm-up dexterous hand rotate a held cube to target yaw angles without dropping it, minimizing the reorientation error.

An accurate description is provided in [Orcahand_description.md](./Orcahand_description.md).

## Objective

The reference metric to minimize is the composite validation score `val_reorient_score = val_orient_rmse + lambda * val_drop_rate`, where lambda = `prepare.DROP_LAMBDA` (= 1.0). Its two components are:

- `val_orient_rmse`: the whole-trajectory RMS yaw error (radians), folded by the cube's 90° symmetry, accumulated over every scored control step;
- `val_drop_rate`: the fraction of episodes in which the cube fell out of the hand at any point — dropping the object is catastrophic and heavily penalized.

Three secondary metrics are reported for context but not used for selection: `val_hold_err` (yaw error restricted to the steady-state hold windows), `val_success` (fraction of goals reached within the success threshold and not dropped), and `val_settle_time` (mean seconds after a goal switch until the error first drops below the threshold).

The metric is computed by `prepare.score_checkpoint`, which reads the cube's physical pose straight off the simulator and compares it against the target.
It is independent of the reward you edit in `model.py`, so reshaping the reward cannot inflate it.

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

The file `prepare.py` defines the task: it compiles the palm-up Orcahand plus the free cube, generates the reorientation goal schedule, splices the agent's controller onto the task, runs one training run, and scores the resulting checkpoint.

This file also contains general configuration that **must not be changed**: the model, the palm-up mounting, the cube and its rest pose, the grasp pose, the goal generator and metric, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, and the scorer. `prepare.py` and everything under `assets/` are read-only.

In short, `prepare.py` defines the task and the evaluation before any tuning takes place.

## `model.py`

The file `model.py` contains the controller: the low-level PD servos and the parts of the PPO controller that shape how the hand reorients the cube.

The agent **can modify** the following in `model.py`:

**Low-level control**

- `HAND_KP`: PD proportional gain (servo stiffness);
- `HAND_KD`: PD derivative gain (servo damping);
- `HAND_ACTION_SCALE`: a multiplier on the policy's raw output that sets how far each joint moves from the grasp pose per unit of action (the scaled output is added to the grasp pose to form the joint target, so a zero action holds the grasp).

**Observations**: the terms the policy sees, and the noise added to each.
The current set is: measured joint positions (`joint_pos`) and velocities (`joint_vel`), the cube position relative to its rest pose (`cube_pos`), the cube orientation (`cube_quat`) and angular velocity (`cube_ang_vel`), the target yaw (`target_yaw`), the folded yaw error (`yaw_err`), and the last action (`actions`). Terms can be added, removed, or re-noised.

**Rewards**: the terms, their weights, and their functional forms. The baseline `rewards` dict contains four terms:

- `reorient` = `reorient_reward`: Gaussian kernel on the folded yaw error, with a tunable kernel width `std` (positive weight — drives the cube to the target);
- `keep_held` = `keep_held_reward`: Gaussian kernel on how far the cube has slipped from its rest pose (positive weight — keeps the object cradled);
- `action_rate` = `action_rate_l2`: a penalty on the action rate (smoothness);
- `reorient_reach` = `reorient_l1` (currently inactive, `weight=0.0`): an L1 yaw-error penalty with a constant gradient. The agent can enable it with a **negative** weight.

**Action distribution**: the numeric parameters of the policy's exploration distribution class `ClampedLogStdGaussian` (`init_std`, `log_std_min`, `log_std_max`).

The agent **cannot change** the actuator torque limit, armature, and friction loss (imported frozen from `prepare.py`), nor the palm-up mounting, the cube, or the grasp pose.

## `train.py`

The file `train.py` runs a single PPO training run: it builds the controller from `model.py`, trains one policy, scores it on the validation batch, and prints the metric.

At the top there is a `config_pars` dictionary with the learning setup: the PPO hyperparameters, the actor/critic network, and the action-distribution parameters. These **can be modified**. The compute budget and the seed are enforced by `prepare.py`, so every run costs the same, and `train.py` must stay a single-run trainer.

## `test.py`

The file `test.py` evaluates the most recent checkpoint on a held-out batch and prints the `test_*` metrics. It is for final reporting only and must never be used to decide which controller to keep (that decision uses `val_reorient_score`). Leave it as-is.

## `view_policy.py`

A utility to visualize a trained policy. It has two modes:

- **interactive viewer** (needs a display): `uv run python view_policy.py`;
- **headless offline video** (used by the loop to show the best model each iteration):
  `MUJOCO_GL=egl uv run python view_policy.py --render best_model/policy.mp4 --checkpoint best_model/model.pt`.

## Running an Experiment

Launch a run and log the metric to `run.log` with:

```bash
uv run python train.py > run.log 2>&1
```

Then read the metric back out (do **not** stream the training log into your context):

```bash
grep -E "val_reorient_score|val_orient_rmse|val_drop_rate|val_success" run.log
```

If the grep is empty, the run crashed; log the run as a crash and move on. One run takes roughly 7 minutes on a laptop RTX GPU.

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

At the beginning, create a file called `results.tsv` containing only the header row. At the same time, `search_journal.md` must be reset for the new experiment (no iteration entries from previous experiments; the iteration count starts again from `0`). If a `best_model/` directory carried over from a previous experiment, clear it too.

### 5. Confirm the Setup

Before launching the first run, confirm that: the run tag is agreed, the branch exists, the relevant files are read, `results.tsv` is initialized, `search_journal.md` is reset, and any old `best_model/` is cleared.

## Experiment Rules

The run is launched as `uv run python train.py > run.log 2>&1`. The objective is to minimize the **composite validation score** `val_reorient_score`.

### What You Can Modify

- `model.py`: PD gains (`HAND_KP`, `HAND_KD`), `HAND_ACTION_SCALE`, the observation set, and the reward terms / weights / forms;
- `train.py`: the PPO hyperparameters, the actor/critic network, and the action-distribution parameters in `config_pars`.

### What You Cannot Modify

- `prepare.py` and everything under `assets/` must not be modified.
- the evaluation protocol and the metric must not be changed.
- the compute budget must not be changed (`TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, `MAX_ITERATIONS`), so every run costs the same.
- keep the actuator target expressions covering all 17 hand joints, and keep the frozen torque limit / armature / friction loss imported from `prepare.py`.
- do not change the palm-up mounting, the cube, or the grasp pose (all frozen in `prepare.py`).
- no new packages or dependencies may be added.
- no loop script may be created inside the repository. `train.py` must stay a single-run trainer.

### Compute Budget, Determinism, and Variance

One run trains for the frozen budget and then scores the checkpoint on the frozen validation batch (`prepare.EVAL_NUM_ENVS` at `prepare.EVAL_SEED`). The evaluation is deterministic given its seed. RL **training**, however, carries seed-to-seed variance — and this contact-rich task is **high variance**, so two controllers can differ in `val_reorient_score` partly by training luck. This motivates the variance guard and the human-in-the-loop review below.

### First Run

The first run of a new experiment is always the baseline: `train.py` run with `model.py` and `train.py` unchanged, so future candidates have a clear reference.

## Variance Guard (RL-specific)

Before promoting a candidate to a **keep** that further work will build on, **confirm** it by re-scoring at the extra seeds in `prepare.CONFIRM_SEEDS` (train with each and average `val_reorient_score`). Only keep candidates whose improvement survives the extra seeds. Given the task's variance, treat single-seed gains with suspicion.

## Tuning Strategy

Prioritize changes with a realistic chance of substantial improvement; avoid tiny nudges until a promising controller family has been found.

1. First, find a regime that reorients the cube toward the target **at all while keeping it held** (drop_rate low). A policy that reorients well but drops often scores badly, and so does one that never turns the cube.
2. Once it reorients without dropping, push the error down: adjust the PD gains (`HAND_KP` / `HAND_KD`) and action scale, tune the reward terms (reorientation kernel width, the `keep_held` weight, the optional `reorient_reach` L1 lever, smoothness), add informative observations, and refine the PPO hyperparameters.
3. Repeat: explore materially different ideas, then refine only the candidates that show clear promise.

Materially different directions worth trying: reward shaping (reach vs. hold vs. anti-drop trade-off), the observation set, PD-gain regimes (stiff vs. compliant fingers), action scale, network size, learning-rate / KL schedules, and exploration.

## Logging Results

When a run is completed, record it in `results.tsv` (tab-separated, Git-tracked, committed alongside the code change). Columns:

```text
commit	reorient_score	orient_rmse	hold_err	drop_rate	success_rate	settle_time	test_orient_rmse	status	description
```

1. `commit`: the short Git commit hash (~7 chars);
2. `reorient_score`: the validation selection metric (minimize) = `orient_rmse + lambda * drop_rate`;
3. `orient_rmse`: the whole-trajectory folded-yaw-error component (radians);
4. `hold_err`: steady-state yaw error at the holds (report);
5. `drop_rate`: fraction of episodes that dropped the cube;
6. `success_rate`: fraction of goals reached within the threshold and not dropped (report);
7. `settle_time`: mean seconds to reorient below the threshold after a goal switch (report);
8. `test_orient_rmse`: from `test.py` if run, otherwise `NA`;
9. `status`: typically `keep` or `discard`;
10. `description`: a short explanation of what the experiment changed.

If a run crashes with no valid result, record `reorient_score=inf`, `orient_rmse=inf`, `test_orient_rmse=NA`, `status=discard`, and a short crash description.

## The Human-in-the-Loop Iteration

This project is **not** autonomous. Every iteration pauses for the user. The loop is:

1. Check the Git state (active branch, current commit).
2. If this is the first run of a brand-new experiment, run the baseline exactly as-is.
3. For every later run, make **one** experimental change to `model.py` and/or `train.py` (guided by the user's latest feedback), and commit it (non-baseline runs are committed before they are logged).
4. Run the experiment (`uv run python train.py > run.log 2>&1`) and read the metric out of `run.log`.
5. Decide keep/discard on `val_reorient_score` (keep only if it improved vs. the current best), applying the variance guard before a final keep.
6. Append a row to `results.tsv` and an entry to `search_journal.md`.
7. When a candidate becomes the **new confirmed best**, copy its checkpoint into `best_model/`, refresh the model card, and render its video (see **Preserving the Best Model**).
8. **Present the current best model to the user and STOP** (see below).
9. Wait for the user's feedback, then use it to choose the next change and continue from step 3.

### Presenting the Best Model (the human-in-the-loop step)

At the end of **every** iteration, before doing anything else, post to the user:

- **The current best model**: its `model.py` / `train.py` config (the changes relative to baseline) and its validation metrics — `reorient_score`, `orient_rmse`, `hold_err`, `drop_rate`, `success_rate`, `settle_time` — plus this iteration's result and whether it was kept or discarded.
- **A short behavior note**: a plain-language description of how the best policy behaves (e.g. "reorients quickly but chatters near the target", "holds the cube well but under-rotates on large targets", "drops on ~15% of episodes").
- **A rendered video** of the current best policy, produced headless with
  `MUJOCO_GL=egl uv run python view_policy.py --render best_model/policy.mp4 --checkpoint best_model/model.pt`
  (tell the user the path so they can watch it).
- **A concrete suggestion** for what to try next, and then **an explicit request for the user's feedback**.

Then **stop and wait**. The user replies with simple, high-level feedback (for example: "it's dropping too much — prioritize keeping it held", "try stiffer fingers", "reorientation looks good, reduce the chatter", "explore more"). Translate that feedback into the next single experimental change. Do not run another training iteration until the user has responded.

Never batch several iterations without pausing, and never continue past the presentation step on your own initiative.

## Commit Rules

Each non-baseline experiment is committed after the code change and before the run result is recorded. If a run is `keep`, its controller code must exist as a Git commit. If a run is `discard`, reset the repository to the best kept commit before starting the next candidate (the search must not continue from a discarded state). Commit messages should be short and descriptive (e.g. `enable reorient_reach L1 at -4`, `raise HAND_KP to 6`). The baseline run may remain uncommitted if it matches the branch's starting state.

## Preserving the Best Model

Checkpoints live under `logs/`/`checkpoints/`, which are git-ignored. To keep the final policy, mirror the best one into the tracked `best_model/` directory:

- On each **new confirmed best**, copy that run's final `model_<n>.pt` (the checkpoint the scorer evaluated; path in `checkpoints/last_run.json`, default-`SEED` run) into `best_model/model.pt`, overwriting the old one, and commit it on the kept commit. Keep only the current best.
- Refresh `best_model/MODEL_CARD.md` with the commit hash, config, and validation metrics.
- Render `best_model/policy.mp4` for that checkpoint (the video shown to the user).
- At convergence, ensure `best_model/` (checkpoint + card + video) is committed before halting.

## Search Journal Rules

`search_journal.md` should be explanatory: after every completed run, write short but explicit sentences stating what was changed, why (the hypothesis), what happened (key metric and notable training behavior), whether it was kept or discarded, the user's feedback for that iteration, and what the next step should be. The journal should make the reasoning of the search loop clear without having to infer it from Git diffs.

## AI Agent Rules

If an AI agent runs the loop, it should:

- read `PROGRAM.md` before starting;
- treat `prepare.py` and everything under `assets/` as read-only;
- modify only `model.py` and `train.py`; keep `train.py` a single-run trainer and create no loop scripts;
- do not add dependencies or change the metric, the compute budget, or the frozen task/hardware;
- use `val_reorient_score` (not the test metric) to decide keep/discard;
- confirm a candidate at `prepare.CONFIRM_SEEDS` before a final keep;
- update `results.tsv` and `search_journal.md` after each completed run;
- create Git commits for non-baseline experiments; ensure every kept run corresponds to a commit;
- after a new confirmed best, copy its checkpoint into `best_model/`, refresh the card, and render the video;
- after a discarded run, reset back to the best kept commit before continuing;
- **at the end of every iteration, present the best model (config + metrics + behavior note + rendered video) and STOP for the user's feedback before making the next change.** This is a human-in-the-loop project: never run consecutive iterations without pausing for the user.
