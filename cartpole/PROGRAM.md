# Cartpole Swing-Up  Program

This folder contains the material used to run the autonomous experimentation loop for the cartpole swing-up + stabilization task. The agent's goal is to tune a sampling-based MPC (MPPI) controller to maximize the success rate of swinging up and stabilizing a cart-pole, while respecting a real-time planning constraint.

## Objective

**Maximise `val_success_rate`** — the fraction of validation episodes that bring
the pole within `±ANGLE_SUCCESS` rad of upright AND the cart within
`±CART_SUCCESS_BOUND` m of centre for **every** step of the final 2 s.

**Subject to a hard real-time constraint:** a run counts only if
`val_feasible` is `True`, i.e. the mean per-step planning time is within the
control period (`control_period_ms`). A config that plans too slowly (too many
samples / too long a horizon) is **not a valid real-time controller** and is a
**discard regardless of its success rate**. This is the compute trade-off — you
cannot buy success with unlimited compute.

**Tie-breakers** among feasible runs with equal `val_success_rate`: lower
`val_mean_cost` (integrated quadratic cost), then lower `val_time_to_upright`.

The metric is computed by `prepare.score_controller`, which reads the physical
pole/cart state straight off the simulator and uses a FROZEN evaluation cost
(`prepare.EVAL_Q`) that is **independent of the cost weights you edit** in
`model.PARAMS` — so reshaping the controller's own cost cannot inflate the metric.

## Files

| File | Role | Editable? |
|---|---|---|
| `prepare.py` | Frozen task: model loader, fixed constants, initial conditions, real-time budget, and the ground-truth scorer `score_controller`. | **NO — read only** |
| `assets/cartpole/cartpole.xml` | Vendored standalone cart-pole model. | **NO — read only** |
| `model.py` | The **controller**: `PARAMS` (horizon, samples, temperature, noise, cost weights) and the MPPI logic + `stage_cost` form. | **YES** |
| `train.py` | Single-run driver: scores `model.PARAMS` on the validation ICs and prints the composite metric. | leave as-is |
| `test.py` | Held-out final evaluation. **Never** used to decide keep/discard. | leave as-is |
| `results.tsv` | Local experiment log (tab-separated, git-untracked). | append only |
| `search_journal.md` | Explanatory log of what/why/result/next. | append only |

## What you can and cannot modify

**You may edit only `model.py`.** In it you are free to change:

- the MPPI hyperparameters in `PARAMS`: `horizon`, `n_samples`, `temperature`,
  `noise_sigma`;
- the cost weights in `PARAMS`: `w_angle`, `w_cart`, `w_velocity`, `w_control`;
- the **form** of `stage_cost` (e.g. add a terminal cost, an energy-shaping term,
  angle wrapping variants), the MPPI update, and the warm-start scheme.

**You must not:**

- modify `prepare.py` or anything under `assets/` — the model, the initial
  conditions, the success definition, the seeds, the episode length, the control
  rate, and the real-time budget are all frozen there;
- change the evaluation protocol, the metric, or the frozen evaluation cost
  `EVAL_Q`;
- change the control period / decimation (that is the real-time budget, not a
  tuning knob) — it is enforced by `prepare.py` regardless;
- add package dependencies, or create any loop script. `train.py` must stay a
  **single-run** driver — *you* are the loop.

## Compute budget & the real-time gate

Every run evaluates the controller closed-loop over the frozen validation ICs
(`prepare.N_VAL_ICS` initial conditions, `prepare.EPISODE_LENGTH_S` each). There
is no training compute to spend; the budget you manage is **planning time per
control step**, which must stay within `prepare.CONTROL_PERIOD_MS`. More
samples / a longer horizon improve control but raise planning time toward (and
past) the real-time budget.

## Running an experiment

```bash
uv run python train.py > run.log 2>&1
```

Then read the metric back out (do NOT stream noisy logs into your context):

```bash
grep -E "val_success_rate|val_feasible|val_mean_cost|val_time_to_upright|val_plan_time_ms" run.log
```

If the grep is empty, the run crashed — inspect with `tail -n 50 run.log`, log
the run as a crash, and move on.

## Experiment loop

1. Check the current git state (branch and commit).
2. **First run = baseline.** On a brand-new experiment, run `train.py` unchanged
   to establish the reference numbers. Do not edit `model.py` for the baseline.
3. For every later run, make **one** experimental change to `model.py`.
4. Commit that change (non-baseline runs must be committed before they are logged).
5. Run `uv run python train.py > run.log 2>&1`.
6. Read `val_success_rate`, `val_feasible`, and the tie-breakers from `run.log`.
7. Decide **keep** or **discard**:
   - if `val_feasible` is `False` → **discard** (not a real-time controller),
     regardless of success;
   - else keep only if `val_success_rate` improved, or tied and a tie-breaker
     (`val_mean_cost`, then `val_time_to_upright`) improved, versus the current best.
8. Optionally run `uv run python test.py` to monitor the held-out
   `test_success_rate`, and record it too. Never use it to decide.
9. Append a row to `results.tsv` and an entry to `search_journal.md`.
10. If the run is **discarded**, `git reset` back to the current best-kept commit
    before starting the next candidate.
11. Continue autonomously unless a real blocker needs the user.

## Determinism note (replaces the RL variance guard)

Results are **deterministic given the fixed seeds**: `success_rate`, `mean_cost`,
and `time_to_upright` reproduce exactly on a re-run, so no multi-seed confirmation
is needed. The one exception is `mean_plan_time_ms`, which is wall-clock and
carries mild machine noise — when a config sits right at the feasibility boundary,
re-run once and keep a small margin below `control_period_ms` before trusting a
`feasible = True`.

## `results.tsv`

Tab-separated, git-untracked, header + one row per completed run:

```text
commit	success_rate	feasible	mean_cost	time_to_upright	plan_time_ms	test_success_rate	status	description
```

- `commit` — short git hash (≈7 chars).
- `success_rate` — the selection metric (fraction, maximize).
- `feasible` — `True`/`False` (real-time gate); a `False` run is always a discard.
- `mean_cost` — integrated frozen quadratic cost (tie-break 1, minimize).
- `time_to_upright` — mean seconds to settle upright (tie-break 2, minimize).
- `plan_time_ms` — mean per-step planning time (report; drives `feasible`).
- `test_success_rate` — from `test.py` if run, else `NA`.
- `status` — `keep` or `discard`.
- `description` — one line on what the run changed.

On a crash, record `success_rate=0`, `feasible=NA`, `status=discard`, and a short
crash note.

## Search strategy

Prioritise changes with a realistic chance of a substantial improvement; avoid
tiny nudges until a promising controller family is already found.

1. First, find a `PARAMS` regime that **swings up reliably while staying
   feasible** — trade `horizon`/`n_samples` against planning time, and balance the
   swing-up (angle) vs stabilization (cart, velocity, effort) cost weights.
2. Once success is high, spend runs lowering `mean_cost` / `time_to_upright`
   without breaking feasibility (e.g. smoother control, better warm start).
3. If a family stalls, jump to a different one: a terminal cost, energy-shaping
   for the swing-up phase, `temperature`/`noise_sigma` re-tuning, or a cheaper
   rollout regime that frees budget for more samples.

## Commit rules

- Commit each non-baseline experiment before logging its result.
- Every **kept** non-baseline run must correspond to a git commit.
- After a **discarded** run, `git reset` to the best-kept commit before the next
  candidate — never continue from discarded code.
- The untouched baseline may stay uncommitted (it is the branch start state).

## Search journal

After every run, append to `search_journal.md` short but explicit sentences: what
changed in `model.py`, the hypothesis behind it, what happened (the metric and the
feasibility flag), keep/discard, and what to try next.

## Setting up a new experiment

1. Agree a run tag with the user (e.g. `gen01`).
2. `git checkout -b autoresearch/<tag>` from `main` (the branch must not exist).
3. Initialise an empty `results.tsv` (header only) and reset `search_journal.md`
   (no entries from previous experiments; iteration count restarts at 0).
4. Read `Cartpole_description.md`, `prepare.py`, `model.py`.
5. Run the baseline, record it, then begin the loop.

## AI agent rules (summary)

- Read this file before starting; treat `prepare.py` and `assets/` as read-only.
- Edit only `model.py`; keep `train.py` a single-run driver.
- Do not create loop scripts, add dependencies, or change the metric / real-time
  budget.
- A run with `feasible = False` is always a discard.
- Use `val_success_rate` (then the tie-breakers), not `test_success_rate`, to
  decide keep/discard.
- Update `results.tsv` and `search_journal.md` after every run.
- Commit non-baseline runs; reset to best-kept after a discard.
- Continue autonomously unless a real blocker requires the user.
