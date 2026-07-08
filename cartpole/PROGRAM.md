# Cartpole Swing-Up Task

This folder contains the material used to run automated controller tuning on the cartpole swing-up + stabilization task. The goal of the project is to tune a sampling-based model-predictive controller (MPPI) that swings a cart-pole up from hanging and holds it upright at the centre of the rail, maximizing the success rate while respecting a hard real-time planning budget.

An accurate description is provided in [Cartpole_description.md](./Cartpole_description.md).

## Objective

The reference metric to optimize is the validation success rate `val_success_rate`, that is the fraction of validation episodes that bring the pole within [-0.05, 0.05] rad of upright **and** the cart within [-0.5, 0.5] m of centre for **every** step of the final 2 s.

In addition, a run counts only if `val_feasible` is `True`, meaning the mean per-step planning time stays within the control period (`control_period_ms`). A config that plans too slowly (too many samples or too long a horizon) is not a valid real-time controller and must be discarded regardless of its success rate.

Among feasible runs with equal `val_success_rate`, ties are broken by two secondary metrics, both minimized: first `val_mean_cost` (integrated quadratic cost), then `val_time_to_upright` (mean seconds until the pole settles upright for good).

The metric is computed by `prepare.score_controller`, which reads the physical pole and cart state straight off the simulator and uses an evaluation cost (`prepare.EVAL_Q`) that is independent of the cost weights you edit in `model.PARAMS`.

## Folder Structure

The main files are:

- `prepare.py`
- `assets/cartpole/cartpole.xml`
- `model.py`
- `train.py`
- `test.py`
- `Cartpole_description.md`

Below is the role of each file.

## `prepare.py`

The file `prepare.py` is responsible for:

- compiling the frozen standalone cart-pole MuJoCo model from
  `assets/cartpole/cartpole.xml`
- defining the fixed task settings constants: the simulation/control timing
  (`SIM_TIMESTEP`, `DECIMATION`, `CONTROL_PERIOD_MS`), the success thresholds
  (`ANGLE_SUCCESS`, `CART_SUCCESS_BOUND`), the episode and settle windows, the
  seeds, and the initial-condition ranges
- building the deterministic initial conditions with `build_ics`
- holding the frozen evaluation cost weights `EVAL_Q` used to report `mean_cost`
- providing the ground-truth scorer `score_controller`, which drives the
  controller closed-loop over a batch of initial conditions and returns the
  composite metric (`success_rate`, `feasible`, `mean_cost`,
  `mean_time_to_upright`, `mean_plan_time_ms`)

This file also contains general configuration parameters that should not be changed. In particular, it defines the model, the initial conditions, the success definition, the seeds, the episode length, the control rate, the real-time budget, and the scorer.

`prepare.py` and everything under `assets/` are read-only. 
In short, `prepare.py` defines the task and the ground-truth evaluation before any tuning takes place.

## `model.py`

The file `model.py` contains the controller: the MPPI logic that swings up and stabilizes the cart-pole.

At the top of the file there is a dictionary called `PARAMS`, which contains the tunable controller parameters, for example:

- `horizon`: the planning horizon in control steps
- `n_samples`: the number of MPPI rollouts sampled per control step
- `temperature`: the softmax (path-integral) temperature
- `noise_sigma`: the exploration std on the sampled controls
- `w_angle`, `w_cart`, `w_velocity`, `w_control`: the controller cost weights

These parameters **can be modified** to improve the controller. 

The file also defines the `stage_cost` form (the vectorized rollout cost used to
weight the samples), the `MPPIController` class (sampling, rollout through the
plant with `mujoco.rollout`, path-integral weighting, and the receding-horizon
warm start), and the `build_controller` factory.

## `train.py`

The file `train.py` is the single-run driver.
It does not perform any training or learning, but the name is kept for consistency with the other benchmarks or tasks. 

It scores the current `model.PARAMS` on the validation initial conditions (`IC_SEED`, 20 ICs) via `prepare.score_controller` and prints the composite metric:

- `val_success_rate` — the selection metric (maximize)
- `val_feasible` — the real-time gate (keep only if `True`)
- `val_mean_cost` — tie-break 1 (minimize)
- `val_time_to_upright` — tie-break 2 (minimize)
- `val_plan_time_ms` — mean per-step planning time, with the budget alongside

## `test.py`

The file `test.py` evaluates the current `model.PARAMS` on a **held-out** batch of
initial conditions (`TEST_IC_SEED`, 40 ICs — a different seed and a larger set
than validation) and prints the corresponding `test_*` metrics.

This file is for monitoring and final reporting **only**. It must **never** be used
to decide which controller to keep — that decision always uses `val_success_rate`
(subject to feasibility) from `train.py`. You may optionally run `test.py` between
experiments to watch how `test_success_rate` tracks the validation metric, but the
search must never select on it. Leave this file as-is.

## Running an Experiment

Launch a run and log the metric to `run.log` with:

```bash
uv run python train.py > run.log 2>&1
```

To visualize the controller in action run:

```bash
uv run python prepare.py --viewer
```
on the validation initial conditions or

```bash
uv run python test.py --viewer
```
on the held-out initial conditions.

## Typical Workflow

To use this folder correctly, the recommended workflow is:

1. Read `Cartpole_description.md` to understand the task.
2. Read `prepare.py` and `model.py` to understand the task and the controller implementation.
3. Modify `model.py` with one experimental idea (hyperparameters, cost weights).
4. Run `train.py` and read the composite metric out of `run.log`.
5. Decide whether to keep or discard the candidate, subject to feasibility.
6. Do not run test.py during the experiment loop. It is reserved for final evaluation by the user only.

## Setting Up a New Experiment

To set up a new experiment, work with the user through the following steps.

### 1. Agree on a Run Tag

Before starting a new run, agree a run tag with the user. A simple convention is a
tag based on the current date or a short progressive label, for example `exp01`.

The branch name should have the form:

- `tuning/<tag>`

This branch must not already exist. Each new experiment should start from a fresh branch created from the current main branch.

### 2. Create the Branch

Create the new branch from the current main branch:

```bash
git checkout -b tuning/<tag>
```

This ensures the experiment starts from a clean and well-defined base.

### 3. Read the In-Scope Files

Before starting, read the main files involved in the experiment. The repository is
small, so the important files should be reviewed completely:

- `Cartpole_description.md`
- `prepare.py` (cannot be modified)
- `model.py` (can be modified)

### 4. Initialize `results.tsv`

At the beginning, create a file called `results.tsv` containing only the header row.
At the same time, `search_journal.md` must also be reset for the new experiment: it should either not exist yet or contain no iteration entries from previous experiments, and its iteration count must start again from `0` for the new branch, just like `results.tsv` starts fresh.

The baseline result is recorded after the first run.

### 5. Confirm the Setup

Before launching the first run, confirm that:

- the run tag has been agreed with the user
- the branch `tuning/<tag>` has been created
- the relevant files have been read
- `results.tsv` has been initialized
- `search_journal.md` has been reset for the new experiment and will start again from iteration `0`

Once the setup is confirmed, experimentation can begin.

## Experiment Rules

The run is launched as:

```bash
uv run python train.py > run.log 2>&1
```

In this project, the main objective is to improve the **validation success rate**
under the real-time feasibility gate. The reference metric to optimize is
`val_success_rate`, with `val_mean_cost` then `val_time_to_upright` as
tie-breakers.

### What You Can Modify

Only the following file should be edited during experiments:

- `model.py`

In it you are free to modify:

- the MPPI hyperparameters in `PARAMS` (`horizon`, `n_samples`, `temperature`,
  `noise_sigma`)
- the controller cost weights in `PARAMS` (`w_angle`, `w_cart`, `w_velocity`,
  `w_control`)
- the functional form of `stage_cost`, the MPPI update, and the warm-start scheme

### What You Cannot Modify

The following constraints must be respected:

- `prepare.py` and everything under `assets/` must not be modified. They are
  read-only: the model, the initial conditions, the success definition, the seeds, the episode length, the control rate, and the real-time budget are all frozen
  there.
- the evaluation protocol, the metric, and the frozen evaluation cost `EVAL_Q` must not be changed.
- the control period and decimation must not be changed — that is the real-time budget, not a tuning knob, and it is enforced by `prepare.py` regardless.
- no new packages or dependencies may be added; only the packages already available in the project may be used.
- no loop script may be created inside the repository. `train.py` must stay a single-run driver — *you* are the loop.

### Determinism

Everything is deterministic except for `mean_plan_time_ms` metric, which is wall-clock and carries mild machine noise.

### Target Metric

The goal is simple: obtain the highest possible `val_success_rate` among feasible runs, breaking ties by lower `val_mean_cost` and then lower `val_time_to_upright`.

The held-out test metric must not be used to decide which controller to keep.

## Tuning Strategy

The tuning strategy should prioritize changes that have a realistic chance of producing substantial improvements. 
Avoid tiny parameter nudges until a promising controller family has already been found.

As a general strategy:

1. First, find a `PARAMS` regime that swings up reliably while staying feasible, e.g. trade `horizon` and `n_samples` against planning time, and balance the swing-up (angle) weight against the stabilization (cart, velocity, effort) weights.
2. Once the success rate is high, spend runs lowering `mean_cost` and `time_to_upright` without breaking feasibility.
3. Repeat this tuning cycle: explore broad alternatives, then refine only the candidates that show clear promise.

### First Run

The first run of a new experiment should always be the baseline run. 
This means `train.py` is executed with `model.py` in its current form, without any change, so that future candidates can be compared against a clear reference result. 
The baseline must measure the branch starting point exactly as it is.

## Logging Results

When an experiment is completed, record it in `results.tsv`. 
This file should be separated by tabs, not comma-separated, and should remain untracked by Git. 
It contains a header row and the following columns:

```text
commit	success_rate	feasible	mean_cost	time_to_upright	plan_time_ms	test_success_rate	status	description
```

The columns mean:

1. `commit`: the short Git commit hash, typically 7 characters
2. `success_rate`: the validation selection metric (fraction, maximize)
3. `feasible`: `True` / `False`, the real-time gate; a `False` run is always a discard
4. `mean_cost`: the integrated frozen quadratic cost (tie-break 1, minimize)
5. `time_to_upright`: the mean seconds to settle upright (tie-break 2, minimize)
6. `plan_time_ms`: the mean per-step planning time (report; drives `feasible`)
7. `test_success_rate`: from `test.py` if run, otherwise `NA`
8. `status`: typically `keep` or `discard`
9. `description`: a short explanation of what the experiment changed

If a run crashes and no valid result is produced, record `success_rate=0`, `feasible=NA`, `status=discard`, and a short crash description.

## Experiment Loop

Experiments are expected to run on a dedicated branch, for example
`tuning/exp01`. The typical experiment loop is:

1. Check the current Git state, including the active branch and current commit.
2. If this is the first run of a brand-new experiment, run the baseline exactly as-is, without modifying `model.py`.
3. For every later run, make **one** experimental change to `model.py`.
4. Create a Git commit for that change (non-baseline runs must be committed before they are logged).
5. Run the experiment with `uv run python train.py > run.log 2>&1` and read the metric out of `run.log`.
6. Decide whether to mark the run `keep` or `discard`:
   - if `val_feasible` is `False`, **discard** it (not a real-time controller), regardless of the success rate;
   - otherwise keep it only if `val_success_rate` improved, or tied and a tie-breaker (`val_mean_cost`, then `val_time_to_upright`) improved, versus the current best.
7. Optionally run `test.py` to monitor `test_success_rate` and record it — never to decide.
8. Append a row to `results.tsv` and an entry to `search_journal.md`.
9. If the run is marked `discard`, reset the repository to the current best kept commit before starting the next candidate.
10. Continue with the next experiment unless a real blocker requires a decision from the user.

## Commit Rules

Each non-baseline experiment should be committed after the code change has been
made and before the run result is recorded. If a run is marked `keep`, the
corresponding controller code must exist as a Git commit — in practice, every kept
non-baseline run should already have its own commit before the run is logged.

If a run is marked `discard`, the search must not continue from that discarded code
state. Before starting the next candidate, reset the repository to the best kept
commit currently known for the branch.

The commit message should be short and descriptive, for example `raise horizon to
60` or `add terminal angle cost`. The baseline run may remain uncommitted if it
corresponds exactly to the starting state of the branch.

The search should always have a clear notion of the current best kept commit. New
experiments should branch logically from that best kept point, not from the latest
discarded attempt.

## Search Journal Rules

`search_journal.md` should be explanatory, not just a terse ledger. After every
completed run, write short but explicit sentences that state:

- what was changed in `model.py`
- why that change was chosen, meaning the hypothesis behind it
- what happened in the run, including the key metric and the feasibility flag
- whether the run was kept or discarded
- what the next step should be

The journal should make it easy for a reader to understand the reasoning of the
search loop without having to infer it from Git diffs alone.

## AI Agent Rules

If an AI agent is launched to run the experiment loop, it should follow these rules:

- read `PROGRAM.md` before starting
- treat `prepare.py` and everything under `assets/` as read-only
- modify only `model.py`
- keep `train.py` a single-run driver; do not create loop scripts inside the
  repository
- do not add dependencies or change the metric, the frozen evaluation cost, or the
  real-time budget
- treat any run with `val_feasible = False` as an automatic discard
- use `val_success_rate` (then the tie-breakers), not the test metric, to decide
  what to keep
- never use `test.py` to decide keep/discard; it is for monitoring and final
  reporting only
- update `results.tsv` after each completed run
- update `search_journal.md` after each completed run
- create Git commits for non-baseline experiments
- ensure every kept non-baseline run corresponds to a Git commit
- after every discarded run, reset back to the best kept commit before continuing
- continue autonomously unless a real blocker requires user input
