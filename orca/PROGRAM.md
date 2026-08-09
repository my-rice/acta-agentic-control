# Orcahand Joint-Tracking Task

This folder contains the material used to run automated controller tuning on the Orcahand contact-free joint-tracking task. 
The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed-base dexterous hand track a time-varying joint-space reference sweeping through a set of named hand poses, minimizing the whole-trajectory tracking error.

An accurate description is provided in [Orcahand_description.md](./Orcahand_description.md).

## Objective

The reference metric to minimize is the composite validation score `val_track_score = val_track_rmse + lambda * val_hold_vel_rmse`, where lambda = `prepare.HOLD_VEL_LAMBDA` (= 0.015). Its two components are:

- `val_track_rmse`: the whole-trajectory RMS joint-position tracking error (radians), accumulated over every control step of the validation batch;
- `val_hold_vel_rmse`: a steady-state smoothness term, the RMS joint velocity (rad/s) during the hold windows. At a hold the reference is static, so any joint motion is unwanted; this term penalizes the oscillation/chatter that a pure position RMSE does not capture.

To provide more context just for reporting but not for selection, three secondary metrics are reported: `val_hold_rmse`, that is the tracking RMSE restricted to the hold windows, `val_settle_time`, that is the mean seconds after a transition until the error first drops below the success threshold, and `val_success`, that is the fraction of held poses reached within the threshold.

The metric is computed by `prepare.score_checkpoint`, which reads the physical joint positions and velocities straight off the simulator and compares them against the reference. 
It is independent of the reward you edit in `model.py`, so reshaping the reward cannot inflate it.

## Folder Structure

The main files are:

- `prepare.py`
- `model.py`
- `train.py`
- `test.py`
- `Orcahand_description.md`

Below is the role of each file.

## `prepare.py`

The file `prepare.py` defines the task: it compiles the contact-free Orcahand model, generates the reference trajectory that sweeps through the named poses, splices the agent's controller onto the task, runs one training run, and scores the resulting checkpoint.

This file also contains general configuration that **must not be changed**: the model, the poses, the reference generator, the actuator hardware, the seeds, the episode length, the control rate, the compute budget, and the scorer. `prepare.py` and everything under `assets/` are read-only.

In short, `prepare.py` defines the task and the evaluation before any tuning takes place.

## `model.py`

The file `model.py` contains the controller: the low-level PD servos and the parts of the PPO controller that shape how the hand tracks the reference.

The agent **can modify** the following in `model.py`:

**Low-level control**

- `HAND_KP`: PD proportional gain (servo stiffness);
- `HAND_KD`: PD derivative gain (servo damping);
- `HAND_ACTION_SCALE`: a multiplier on the policy's raw output that sets how far each joint moves from home per unit of action (the scaled output is added to the home pose to form the joint target).

**Observations**: the terms the policy sees, and the noise added to each. 
The current set is: measured joint positions (`joint_pos`) and velocities (`joint_vel`), the reference position (`ref_pos`) and velocity (`ref_vel`), the tracking error (`track_err`), and the last action (`actions`). Terms can be added, removed, or re-noised.

**Rewards**: the terms, their weights, and their functional forms. The baseline `rewards` dict contains four terms:

- `track_pos` = `joint_tracking_reward`: Gaussian kernel on the position tracking error, with a tunable kernel width `std`;
- `action_rate` = `action_rate_l2`: a penalty on the action rate (smoothness);
- `track_reach` = `joint_tracking_l1` (this term is currently inactive, that is `weight=0.0`): an L1 position-error penalty. The agent can decide to enable it with a **negative** weight;
- `track_vel` = `joint_vel_tracking_reward` (this term is currently inactive, that is `weight=0.0`): Gaussian kernel on the velocity tracking error, with its own `std`. The agent can decide to enable it with a **positive** weight.

**Action distribution**: the numeric parameters of the policy's exploration distribution class `ClampedLogStdGaussian` (`init_std`, `log_std_min`, `log_std_max`).

The agent **cannot change** the actuator torque limit, armature, and friction loss from `prepare.py`.

## `train.py`

The file `train.py` runs a single PPO training run: it builds the controller from `model.py`, trains one policy, scores it on the validation batch, and prints the metric.

At the top there is a `config_pars` dictionary with the learning setup: the PPO hyperparameters, the actor/critic network, and the action-distribution parameters. These **can be modified**. The compute budget and the seed are enforced by `prepare.py`, so every run costs the same, and `train.py` must stay a single-run trainer.

## `test.py`

The file `test.py` evaluates the most recent checkpoint on a held-out batch and prints the `test_*` metrics. It is for final reporting only and must never be used to decide which controller to keep. Leave it as-is.

## Utilities (optional)

Two optional scripts help visualize the task. They are for human debugging and are **not** part of the experiment loop:

- `view_reference.py`: plays the target pose sweep (the reference trajectory) in a viewer, with no policy involved;
- `view_policy.py`: loads the most recent trained checkpoint and plays the learned policy driving the hand.

Both open a viewer and need a display. The tuning agent does not need to run them.

## Running an Experiment

Launch a run and log the metric to `run.log` with:

```bash
uv run python train.py > run.log 2>&1
```

Then read the metric back out (do **not** stream the training log into your context):

```bash
grep -E "val_track_score|val_track_rmse|val_success" run.log
```

If the grep is empty, the run crashed, log the run as a crash, and move on.

To visualize the hand in a viewer. This is only for debugging and is not part of the experiment loop. The viewer is slow and will not run on a headless server. Launch it with:

```bash
uv run python prepare.py --viewer
```

## Typical Workflow

To use this folder correctly, the recommended workflow is:

1. Read `OrcaHand_description.md` to understand the task.
2. Read `prepare.py`, `model.py`, and `train.py` to understand the task and the controller implementation.
3. Modify `model.py` and/or `train.py` with **one** experimental idea per run.
4. Run `train.py` and read the metric out of `run.log`.
5. Decide whether to keep or discard the candidate on `val_track_score`.
6. Do not run `test.py` during the experiment loop. It is reserved for final evaluation by the user only.

## Setting Up a New Experiment

To set up a new experiment, work with the user through the following steps.

### 1. Agree on a Run Tag

Before starting a new run, agree a run tag with the user. A simple convention is a tag based on the current date or a short progressive label, for example `exp01`. The branch name should have the form `orca_tracking_tuning/<tag>` and must not already exist. Each new experiment should start from a fresh branch created from the current main branch.

### 2. Create the Branch

```bash
git checkout -b orca_tracking_tuning/<tag>
```

This ensures the experiment starts from a clean and well-defined base.

### 3. Read the In-Scope Files

Before starting, read the main files involved in the experiment:

- `OrcaHand_description.md`
- `prepare.py` (cannot be modified)
- `model.py` (can be modified)
- `train.py` (can be modified)

### 4. Initialize `results.tsv`

At the beginning, create a file called `results.tsv` containing only the header row. At the same time, `search_journal.md` must also be reset for the new experiment: it should either not exist yet or contain no iteration entries from previous experiments, and its iteration count must start again from `0` for the new branch, just like `results.tsv` starts fresh. If a `best_model/` directory carried over from a previous experiment, clear it too, so it only ever holds the current experiment's best (see **Preserving the Best Model**).

The baseline result is recorded after the first run.

### 5. Confirm the Setup

Before launching the first run, confirm that:

- the run tag has been agreed with the user;
- the branch `orca_tracking_tuning/<tag>` has been created;
- the relevant files have been read;
- `results.tsv` has been initialized;
- `search_journal.md` has been reset for the new experiment and will start again from iteration `0`;
- any `best_model/` from a previous experiment has been cleared.

Once the setup is confirmed, experimentation can begin.

## Experiment Rules

The run is launched as:

```bash
uv run python train.py > run.log 2>&1
```

In this project, the main objective is to minimize the **composite validation score** `val_track_score` (tracking error + smoothness penalty).

### What You Can Modify

Only the following files should be edited during experiments:

- `model.py`: PD gains (`HAND_KP`, `HAND_KD`), `HAND_ACTION_SCALE`, the observation set, and the reward terms / weights / forms;
- `train.py`: the PPO hyperparameters, the actor/critic network, and the action-distribution parameters in `config_pars`.

### What You Cannot Modify

The following constraints must be respected:

- `prepare.py` and everything under `assets/` must not be modified.
- the evaluation protocol and the metric must not be changed.
- the compute budget must not be changed (`TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, and `MAX_ITERATIONS`), so every run costs the same.
- keep the actuator target expressions covering all 17 hand joints, and keep the frozen torque limit / armature imported from `prepare.py`.
- no new packages or dependencies may be added; only the packages already available in the project may be used.
- no loop script may be created inside the repository. `train.py` must stay a single-run trainer.

### Compute Budget

One run trains for the frozen budget (`prepare.MAX_ITERATIONS` iterations over `prepare.TRAIN_NUM_ENVS` environments) and then scores the resulting checkpoint on the frozen validation batch (`prepare.EVAL_NUM_ENVS` environments at `prepare.EVAL_SEED`). Reaching the iteration budget is the **normal** stopping condition, not a failure. The training seed is fixed (`prepare.SEED`) so runs differ only by your controller / hyperparameter changes.

### Determinism and Variance

The evaluation is deterministic given its seed (contacts disabled, no observation noise at eval, mean-action policy). 
However, RL **training** carries seed-to-seed variance: two controllers can differ in `val_track_score` partly by training luck. This motivates the variance guard below.

### Target Metric

The goal is simple: obtain the lowest possible `val_track_score`. The held-out test metric must not be used to decide which controller to keep.

## Variance Guard (RL-specific)

RL results vary across training seeds. 
Before promoting a candidate to a final **keep** that you will build further work on, **confirm** it by re-scoring at the extra seeds in `prepare.CONFIRM_SEEDS` (train with each and average `val_track_score`).
Only keep candidates whose improvement survives the extra seeds.

## Tuning Strategy

The tuning strategy should prioritize changes that have a realistic chance of producing substantial improvements. Avoid tiny parameter nudges until a promising controller family has already been found.

As a general strategy:

1. First, find a regime that reaches and tracks the poses at all.
2. Once the hand tracks, push the transient error down: sligthly modify the controller gains (`HAND_KP` / `HAND_KD`), add feedforward-friendly observations, tune the reward terms, and refine the PPO hyperparameters.
3. Repeat this cycle: explore materially different ideas, then refine only the candidates that show clear promise.

Materially different directions worth trying: reward shaping, the observation set, PD-gain regimes (stiff vs. compliant), network size, learning-rate / KL schedules, and exploration, etc.

### First Run

The first run of a new experiment should always be the baseline run: `train.py` executed with `model.py` and `train.py` in their current form, without any change, so that future candidates can be compared against a clear reference. The baseline must measure the branch starting point exactly as it is.

## Logging Results

When an experiment is completed, record it in `results.tsv`. This file should be tab-separated (not comma-separated) and is tracked by Git (committed alongside the code change for each experiment). It contains a header row and the following columns:

```text
commit	track_score	track_rmse	hold_rmse	hold_vel_rmse	settle_time	success_rate	test_track_rmse	status	description
```

The columns mean:

1. `commit`: the short Git commit hash, typically 7 characters;
2. `track_score`: the validation selection metric (minimize) = `track_rmse + lambda * hold_vel_rmse`;
3. `track_rmse`: the whole-trajectory position-tracking RMSE component (radians);
4. `hold_rmse`: steady-state tracking RMSE at the holds (report);
5. `hold_vel_rmse`: steady-state smoothness component (RMS joint velocity at the holds, rad/s);
6. `settle_time`: mean seconds to settle below the threshold after a move (report);
7. `success_rate`: fraction of held poses reached within the threshold (report);
8. `test_track_rmse`: from `test.py` if run, otherwise `NA`;
9. `status`: typically `keep` or `discard`;
10. `description`: a short explanation of what the experiment changed.

If a run crashes and no valid result is produced, record `track_score=inf`, `track_rmse=inf`, `test_track_rmse=NA`, `status=discard`, and a short crash description.

## Experiment Loop

Experiments are expected to run on a dedicated branch, for example `orca_tracking_tuning/exp01`. The typical experiment loop is:

1. Check the current Git state, including the active branch and current commit.
2. If this is the first run of a brand-new experiment, run the baseline exactly as-is, without modifying `model.py` or `train.py`.
3. For every later run, make **one** experimental change to `model.py` and/or `train.py`.
4. Create a Git commit for that change (non-baseline runs must be committed before they are logged).
5. Run the experiment with `uv run python train.py > run.log 2>&1` and read the metric out of `run.log`.
6. Decide whether to mark the run `keep` or `discard`: keep only if `val_track_score` improved (decreased) versus the current best.
7. Optionally run `test.py` to monitor `test_track_rmse` and record it — never to decide.
8. Append a row to `results.tsv` and an entry to `search_journal.md`.
9. Before promoting a candidate to a **final keep** re-train the exact same config at the extra seeds in `prepare.CONFIRM_SEEDS`, then average `val_track_score` across all seeds. Keep the candidate only if its improvement over the current best survives that average; otherwise discard it (see the Variance Guard section).
10. When a candidate becomes the **new confirmed best**, copy its final checkpoint into the tracked `best_model/` directory and commit it (see **Preserving the Best Model**), so the trained policy is preserved with the branch.
11. If the run is marked `discard`, reset the repository to the current best kept commit before starting the next candidate.
12. Continue with the next experiment unless a real blocker requires a decision from the user.

## Commit Rules

Each non-baseline experiment should be committed after the code change has been made and before the run result is recorded. If a run is marked `keep`, the corresponding controller code must exist as a Git commit.

If a run is marked `discard`, the search must not continue from that discarded code state. Before starting the next candidate, reset the repository to the best kept commit currently known for the branch.

The commit message should be short and descriptive, for example `raise HAND_KP to 8` or `widen tracking-kernel std`. The baseline run may remain uncommitted if it corresponds exactly to the starting state of the branch.

## Preserving the Best Model

Checkpoints live under `logs/`/`checkpoints/`, which are git-ignored — so the trained network isn't saved by default. To keep the final policy, mirror the best one into the tracked `best_model/` directory (not git-ignored):

- On each **new confirmed best**, copy that run's final `model_<n>.pt` (the checkpoint the scorer evaluated; path in `checkpoints/last_run.json`, default-`SEED` run) into `best_model/`, overwriting the old one, and commit it on the kept commit. Keep only the current best.
- Refresh `best_model/MODEL_CARD.md` with the commit hash, config, and validation metrics.
- At convergence, ensure `best_model/` is committed before halting.

## Search Journal Rules

`search_journal.md` should be explanatory: after every completed run, write short but explicit sentences that state:

- what was changed in `model.py` / `train.py`;
- why that change was chosen, meaning the hypothesis behind it;
- what happened in the run, including the key metric and any notable training behaviour;
- whether the run was kept or discarded;
- what the next step should be.

The journal should make it easy for a reader to understand the reasoning of the search loop without having to infer it from Git diffs alone.

## AI Agent Rules

If an AI agent is launched to run the experiment loop, it should follow these rules:

- read `PROGRAM.md` before starting;
- treat `prepare.py` and everything under `assets/` as read-only;
- modify only `model.py` and `train.py`; keep `train.py` a single-run trainer and do not create loop scripts inside the repository;
- do not add dependencies or change the metric, the compute budget, or the actuator hardware;
- use `val_track_score` (not the test metric) to decide keep/discard;
- confirm a candidate at `prepare.CONFIRM_SEEDS` before a final keep;
- update `results.tsv` after each completed run;
- update `search_journal.md` after each completed run;
- create Git commits for non-baseline experiments;
- ensure every kept non-baseline run corresponds to a Git commit;
- after a new confirmed best, copy its final checkpoint into the tracked `best_model/` directory and commit it, so the final policy survives the experiment (`logs/` and `checkpoints/` are git-ignored);
- after every discarded run, reset back to the best kept commit before continuing;
- continue autonomously unless a real blocker requires user input.

## Autonomous Operation

To avoid stopping on every action, the agent must be granted the permissions below **once, before the first run**, using whatever mechanism the agent/harness provides. If the harness prompts for permissions interactively, the agent should **request this entire set up front**, then proceed without further interruption.

### Permissions the loop requires

- **Edit** these files freely: `model.py`, `train.py`, `results.tsv`, `search_journal.md`, and the `best_model/` directory.
- **Never edit** — these are frozen (the task and metric live here): `prepare.py`, everything under `assets/`, and `test.py`. If the harness supports deny rules, denying edits to these is recommended as a hard safety guard.
- **Run shell commands**: the training command (`uv run python train.py > run.log 2>&1`), reading the log (`grep`, `tail` on `run.log`), and git (`add`, `commit`, `checkout`, `reset`, `status`, `log`).
- **No network access or package installation is needed**: the environment is fully provisioned.

### Stop conditions

Halt the loop and write a convergence summary to `search_journal.md` when the **first** of these is met:

- **30 iterations** total (hard cap), counting logged experiment iterations (rows in `results.tsv`); confirmation reruns at `prepare.CONFIRM_SEEDS` do not count;
- **5 consecutive discards** with no new best;
- **2 consecutive crashes**, or an unrecoverable all-infeasible regime.
