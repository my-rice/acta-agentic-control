# Orcahand Joint-Tracking Task

This folder contains the material used to run automated controller tuning on the Orcahand contact-free joint-tracking task. The goal of the project is to tune a reinforcement-learning controller (PPO) that makes a fixed-base dexterous hand track a time-varying joint-space reference sweeping through a set of named hand poses, minimizing the whole-trajectory tracking error.

An accurate description is provided in [Orcahand_description.md](./Orcahand_description.md).

## Objective

The reference metric to optimize is the validation tracking error `val_track_rmse` (**minimize**): the whole-trajectory RMS joint-position tracking error (radians), accumulated over every control step of the validation batch.

Reported alongside, for human reading only, are three secondary metrics: `val_hold_rmse` (tracking RMSE restricted to the hold windows — steady-state accuracy), `val_settle_time` (mean seconds after a transition until the error first drops below the success threshold), and `val_success` (fraction of held poses reached within the threshold). These are informative but do **not** drive keep/discard decisions.

The metric is computed by `prepare.score_checkpoint`, which reads the physical joint positions straight off the simulator and compares them against the frozen reference. It is **independent of the reward** you edit in `model.py`, so reshaping the reward cannot inflate it — the reward is a means, the metric is the ground truth.

## Folder Structure

The main files are:

- `prepare.py`
- `assets/orcahand/`
- `model.py`
- `train.py`
- `test.py`
- `OrcaHand_description.md`

Below is the role of each file.

## `prepare.py`

The file `prepare.py` is responsible for:

- compiling the frozen Orcahand MuJoCo model from the vendored MJCF bundle in
  `assets/orcahand/`, with contacts globally disabled;
- defining the fixed task-setting constants: the simulation/control timing
  (`SIM_TIMESTEP`, `DECIMATION`), the named target poses and the reference
  schedule (`POSES`, `HOLD_STEPS`, `MOVE_STEPS`), the frozen actuator hardware
  (`HAND_EFFORT_LIMIT`, `HAND_ARMATURE`), the random initial-pose noise, the
  success threshold, the seeds, and the compute budget;
- defining `JointTrackingCommand`, the frozen command term that generates the
  min-jerk reference trajectory (a random permutation of the poses each episode),
  exposes it to the observations, and reports the ground-truth tracking error;
- assembling the environment with `build_env_cfg(controller)`, which splices the
  agent's controller from `model.py` onto this frozen task;
- providing the single-run training driver `train_once`, which enforces the
  frozen compute budget regardless of what is set in `train.py`;
- providing the ground-truth scorer `score_checkpoint`, which runs a
  deterministic, seeded, many-env rollout and returns the composite metric
  (`track_rmse`, `hold_rmse`, `settle_time`, `success_rate`).

This file also contains general configuration that must not be changed: the model, the poses, the reference generator, the actuator hardware, the success definition, the seeds, the episode length, the control rate, the compute budget, and the scorer.

`prepare.py` and everything under `assets/` are read-only. In short, `prepare.py` defines the task and the ground-truth evaluation before any tuning takes place.

## `model.py`

The file `model.py` contains the controller: the low-level PD servos and the pieces of the PPO controller that shape how the hand tracks the reference. Its `build_controller()` returns the tunable parts that `prepare.build_env_cfg` splices onto the frozen task.

These parts **can be modified** to improve the controller:

- `HAND_KP`, `HAND_KD` — the PD position-servo gains (stiffness / damping);
- `HAND_ACTION_SCALE` — how the policy action maps to a joint-target offset;
- the **observations** — what the policy sees (measured joints, the reference
  position and velocity, the tracking error, the last action);
- the **rewards** — the terms, weights, and functional forms (tracking kernels,
  reaching drive, velocity tracking, action-rate and effort penalties).

The actuator torque limit, armature, and friction loss are **frozen hardware** imported from `prepare.py`: keep them as imported, and keep the actuator target expressions covering all 17 hand joints (that is the robot, not a knob).

## `train.py`

The file `train.py` is the single-run PPO trainer. It builds the controller from `model.py`, trains one policy for the frozen budget via `prepare.train_once`, scores the resulting checkpoint on the frozen validation batch, and prints the metric.

At the top there is a `config_pars` dict with the tunable learning setup, which **can be modified**:

- the PPO algorithm hyperparameters (`learning_rate`, `schedule`, `gamma`,
  `lam`, `entropy_coef`, `desired_kl`, `clip_param`, epochs, mini-batches, …);
- the actor/critic network (`hidden_dims`, `activation`, `obs_normalization`);
- the action distribution (`init_std`, `log_std_min`, `log_std_max`).

The compute budget (`num_envs`, `num_steps_per_env`, `max_iterations`) and the seed are overwritten by the frozen values in `prepare.train_once`, so every run costs the same regardless of what is set here. `train.py` must stay a **single-run** trainer — *you* are the loop.

The printed metrics are:

- `val_track_rmse` — the selection metric (minimize);
- `val_hold_rmse`, `val_settle_time`, `val_success` — report only.

## `test.py`

The file `test.py` evaluates the checkpoint from the most recent `train.py` run on a **held-out** batch (`TEST_SEED`, a different seed and a larger env batch than validation) and prints the corresponding `test_*` metrics.

This file is for monitoring and final reporting **only**. It must **never** be used to decide which controller to keep — that decision always uses `val_track_rmse` from `train.py`. You may optionally run it between experiments to watch how `test_track_rmse` tracks the validation metric, but the search must never select on it. Leave this file as-is.

## Running an Experiment

Launch a run and log the metric to `run.log` with:

```bash
uv run python train.py > run.log 2>&1
```

Then read the metric back out (do **not** stream the training log into your context):

```bash
grep -E "val_track_rmse|val_success" run.log
```

If the grep is empty, the run crashed — inspect with `tail -n 50 run.log`, log the run as a crash, and move on.

To visualize the hand in a viewer:

```bash
uv run python prepare.py --viewer
```

## Typical Workflow

To use this folder correctly, the recommended workflow is:

1. Read `OrcaHand_description.md` to understand the task.
2. Read `prepare.py`, `model.py`, and `train.py` to understand the task and the controller implementation.
3. Modify `model.py` and/or `train.py` with **one** experimental idea per run.
4. Run `train.py` and read the metric out of `run.log`.
5. Decide whether to keep or discard the candidate on `val_track_rmse`.
6. Do not run `test.py` during the experiment loop. It is reserved for final evaluation by the user only.

## Setting Up a New Experiment

To set up a new experiment, work with the user through the following steps.

### 1. Agree on a Run Tag

Before starting a new run, agree a run tag with the user. A simple convention is a tag based on the current date or a short progressive label, for example `exp01`. The branch name should have the form `tuning/<tag>` and must not already exist. Each new experiment should start from a fresh branch created from the current main branch.

### 2. Create the Branch

```bash
git checkout -b tuning/<tag>
```

This ensures the experiment starts from a clean and well-defined base.

### 3. Read the In-Scope Files

Before starting, read the main files involved in the experiment. The repository is small, so the important files should be reviewed completely:

- `OrcaHand_description.md`
- `prepare.py` (cannot be modified)
- `model.py` (can be modified)
- `train.py` (can be modified)

### 4. Initialize `results.tsv`

At the beginning, create a file called `results.tsv` containing only the header row. At the same time, `search_journal.md` must also be reset for the new experiment: it should either not exist yet or contain no iteration entries from previous experiments, and its iteration count must start again from `0` for the new branch, just like `results.tsv` starts fresh.

The baseline result is recorded after the first run.

### 5. Confirm the Setup

Before launching the first run, confirm that:

- the run tag has been agreed with the user;
- the branch `tuning/<tag>` has been created;
- the relevant files have been read;
- `results.tsv` has been initialized;
- `search_journal.md` has been reset for the new experiment and will start again from iteration `0`.

Once the setup is confirmed, experimentation can begin.

## Experiment Rules

The run is launched as:

```bash
uv run python train.py > run.log 2>&1
```

In this project, the main objective is to minimize the **validation tracking error** `val_track_rmse`.

### What You Can Modify

Only the following files should be edited during experiments:

- `model.py` — PD gains (`HAND_KP`, `HAND_KD`), `HAND_ACTION_SCALE`, the
  observation set, and the reward terms / weights / forms;
- `train.py` — the PPO hyperparameters, the actor/critic network, and the
  action-distribution parameters in `config_pars`.

### What You Cannot Modify

The following constraints must be respected:

- `prepare.py` and everything under `assets/` must not be modified. They are read-only: the model, the poses, the reference generator, the actuator hardware (torque limit and armature), the success definition, the seeds, the episode length, the control rate, the compute budget, and the scorer are all frozen there.
- the evaluation protocol and the metric must not be changed.
- the compute budget must not be changed. `prepare.train_once` enforces the frozen `TRAIN_NUM_ENVS`, `NUM_STEPS_PER_ENV`, and `MAX_ITERATIONS` regardless of what is set in `train.py`, so every run costs the same.
- keep the actuator target expressions covering all 17 hand joints, and keep the frozen torque limit / armature imported from `prepare.py` — that is the hardware, not a tuning knob.
- no new packages or dependencies may be added; only the packages already available in the project may be used.
- no loop script may be created inside the repository. `train.py` must stay a single-run trainer — *you* are the loop.

### Compute Budget

One run trains for the frozen budget (`prepare.MAX_ITERATIONS` iterations over `prepare.TRAIN_NUM_ENVS` environments) and then scores the resulting checkpoint on the frozen validation batch (`prepare.EVAL_NUM_ENVS` environments at `prepare.EVAL_SEED`). Reaching the iteration budget is the **normal** stopping condition, not a failure. The training seed is fixed (`prepare.SEED`) so runs differ only by your controller / hyperparameter changes.

### Determinism and Variance

The evaluation is deterministic given its seed (contacts disabled, no observation noise at eval, mean-action policy). However, RL **training** carries seed-to-seed variance: two controllers can differ in `val_track_rmse` partly by training luck. This motivates the variance guard below.

### Target Metric

The goal is simple: obtain the lowest possible `val_track_rmse`. The held-out test metric must not be used to decide which controller to keep.

## Variance Guard (RL-specific)

RL results vary across training seeds. Before promoting a candidate to a final **keep** that you will build further work on, **confirm** it by re-scoring at the extra seeds in `prepare.CONFIRM_SEEDS` (train with each and average `val_track_rmse`). Only keep candidates whose improvement survives the extra seeds — this prevents chasing single-seed luck.

## Tuning Strategy

The tuning strategy should prioritize changes that have a realistic chance of producing substantial improvements. Avoid tiny parameter nudges until a promising controller family has already been found.

As a general strategy:

1. First, find a regime that **reaches and tracks the poses at all** — this typically means enough exploration (`init_std`, entropy) and a reward that keeps a gradient on the far, high-amplitude joints. A controller that only polishes the easy joints will plateau far from the achievable error.
2. Once the hand tracks, push the transient error down: raise the servo bandwidth (`HAND_KP` / `HAND_KD`) toward what the frozen torque limit allows, add feedforward-friendly observations/rewards, and refine the PPO setup.
3. Repeat this cycle: explore materially different ideas, then refine only the candidates that show clear promise.

Materially different directions worth trying: reward shaping (tracking-kernel width, reaching drive, velocity tracking, smoothness), the observation set (reference lookahead, error), PD-gain regimes (stiff vs. compliant), network size, learning-rate / KL schedules, and exploration (`init_std`, log-std bounds, entropy).

### First Run

The first run of a new experiment should always be the baseline run: `train.py` executed with `model.py` and `train.py` in their current form, without any change, so that future candidates can be compared against a clear reference. The baseline must measure the branch starting point exactly as it is.

## Logging Results

When an experiment is completed, record it in `results.tsv`. This file should be tab-separated (not comma-separated) and remain untracked by Git. It contains a header row and the following columns:

```text
commit	track_rmse	hold_rmse	settle_time	success_rate	test_track_rmse	status	description
```

The columns mean:

1. `commit`: the short Git commit hash, typically 7 characters;
2. `track_rmse`: the validation selection metric (radians, minimize);
3. `hold_rmse`: steady-state tracking RMSE at the holds (report);
4. `settle_time`: mean seconds to settle below the threshold after a move (report);
5. `success_rate`: fraction of held poses reached within the threshold (report);
6. `test_track_rmse`: from `test.py` if run, otherwise `NA`;
7. `status`: typically `keep` or `discard`;
8. `description`: a short explanation of what the experiment changed.

If a run crashes and no valid result is produced, record `track_rmse=inf`, `test_track_rmse=NA`, `status=discard`, and a short crash description.

## Experiment Loop

Experiments are expected to run on a dedicated branch, for example `tuning/exp01`. The typical experiment loop is:

1. Check the current Git state, including the active branch and current commit.
2. If this is the first run of a brand-new experiment, run the baseline exactly as-is, without modifying `model.py` or `train.py`.
3. For every later run, make **one** experimental change to `model.py` and/or `train.py`.
4. Create a Git commit for that change (non-baseline runs must be committed before they are logged).
5. Run the experiment with `uv run python train.py > run.log 2>&1` and read the metric out of `run.log`.
6. Decide whether to mark the run `keep` or `discard`: keep only if `val_track_rmse` improved (decreased) versus the current best.
7. Optionally run `test.py` to monitor `test_track_rmse` and record it — never to decide.
8. Append a row to `results.tsv` and an entry to `search_journal.md`.
9. Before promoting a candidate to a final keep, confirm it at `prepare.CONFIRM_SEEDS` (see the variance guard).
10. If the run is marked `discard`, reset the repository to the current best kept commit before starting the next candidate.
11. Continue with the next experiment unless a real blocker requires a decision from the user.

## Commit Rules

Each non-baseline experiment should be committed after the code change has been made and before the run result is recorded. If a run is marked `keep`, the corresponding controller code must exist as a Git commit — in practice, every kept non-baseline run should already have its own commit before the run is logged.

If a run is marked `discard`, the search must not continue from that discarded code state. Before starting the next candidate, reset the repository to the best kept commit currently known for the branch.

The commit message should be short and descriptive, for example `raise HAND_KP to 8` or `widen tracking-kernel std`. The baseline run may remain uncommitted if it corresponds exactly to the starting state of the branch.

## Search Journal Rules

`search_journal.md` should be explanatory, not just a terse ledger. After every completed run, write short but explicit sentences that state:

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
- use `val_track_rmse` (not the test metric) to decide keep/discard;
- confirm a candidate at `prepare.CONFIRM_SEEDS` before a final keep;
- update `results.tsv` after each completed run;
- update `search_journal.md` after each completed run;
- create Git commits for non-baseline experiments;
- ensure every kept non-baseline run corresponds to a Git commit;
- after every discarded run, reset back to the best kept commit before continuing;
- continue autonomously unless a real blocker requires user input.
