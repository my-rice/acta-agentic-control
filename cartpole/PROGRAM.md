# Cartpole Swing-Up Task Protocol

This folder contains the material used to run automated controller tuning on the cartpole swing-up + stabilization task. The goal of the project is to tune a sampling-based model-predictive controller (MPPI) that swings a cart-pole up from hanging and holds it upright at the centre of the rail, maximizing the success rate while respecting a hard real-time planning budget.

---

## 1. The Task

### Plant

- A cart on a horizontal rail with a single **un-actuated** pole hinged on top, simulated in MuJoCo. The only actuator is a force motor on the cart, so the pole is driven indirectly, by moving the cart.
- **State**: `[cart_position, pole_angle, cart_velocity, pole_angular_velocity]`. The cart position spans `[-1.8, 1.8]` m, the pole angle spans `(-pi, pi]` rad (0 = upright), and the velocities are unbounded.
- **Input**: one scalar cart force command in `[-1, 1]` (`ctrlrange = [-1, 1]`, `gear = 10`), applied at 50 Hz.
- **Scored output**: the pole angle and the cart position over the final 2 s.

### Episode

Each episode starts with the pole hanging down (`pole_angle = pi + eps`, with `eps` a small perturbation) and the cart near centre, at rest. The controller must swing the pole up and then stabilize it upright (`pole_angle = 0`) while keeping the cart near centre (`cart_position = 0`).

- Simulation timestep `0.01 s`, contacts disabled.
- Control decimation `2`, i.e. **50 Hz** control, a **20 ms** real-time budget.
- Episode length 10 s (500 control steps); the final 2 s is the settle window.

### Baseline controller

The baseline in `model.py` is an MPPI (Model Predictive Path Integral) controller. 
Each control step it samples many noisy control sequences over a finite horizon, rolls them out through the plant model with `mujoco.rollout`, scores each rollout with a quadratic cost, and combines them with a softmax weighting to update its nominal plan; it applies the first control and recedes the horizon.

### Metric

The selection metric to **minimize** is **`val_cartpole_score`**. It is a single number, defined per initial condition (IC):

> Each IC costs its integrated frozen quadratic cost. If the controller did not end up **holding** the pole upright on that IC, it is additionally charged `prepare.FAIL_COST` — what doing nothing would have cost.

Averaged over the validation ICs that is exactly

```
val_cartpole_score = val_mean_cost + (1 - val_success_rate) * FAIL_COST      (minimize)
```

- `val_mean_cost` is the mean integrated cost under the frozen weights `prepare.EVAL_Q`.
- `val_success_rate` is the fraction of ICs for which the pole holds within `[-0.05, 0.05]` rad of upright **and** the cart within `[-0.5, 0.5]` m of centre at **every** step of the final 2 s.
- `prepare.FAIL_COST` = 96.15, the integrated cost of a zero-control rollout, measured once and frozen so the metric has no free weight. Running `prepare.py` directly re-measures it and aborts if the plant no longer produces that value; setup does this before the first run (Section 4, step 4), because a silent change here would rescale every score in the campaign.

**There are no secondary metrics and no tie-breakers.** This is the whole selection rule, and it replaces the previous lexicographic rule (max `success_rate`, then min `mean_cost`, then min `time_to_upright`) for two reasons. `success_rate` saturates: it reaches 1.0 for nearly every competent controller and from then on carries no signal at all, so the search was in practice being ranked on a tie-breaker. And `mean_cost` on its own is not safe either — a controller that gives up cheaply can integrate less error than one that commits to a vigorous catch, so cost alone would reward not trying. Charging failures the do-nothing cost fixes both in one scalar, in cost units, with no weight to tune.

`val_time_to_upright` is **reported but not selected on**: the integrated cost already charges for a slow swing-up, so it added no independent information.

### The real-time gate

A run counts only if **`val_feasible`** is `True`, meaning the mean per-step planning time stays within the control period (`control_period_ms` = 20 ms). 
A config that plans too slowly is not a real-time controller and is discarded **regardless of its score**. This is a hard constraint, not a term in the metric: there is no amount of score that buys a controller which cannot run in real time.

The metric is computed by `prepare.score_controller`, which reads the physical pole and cart state straight off the simulator and uses a frozen evaluation cost (`prepare.EVAL_Q`) independent of any cost weights you edit. 
Reshaping the controller's own cost therefore cannot inflate the metric.

Keep/discard decisions use the validation batch (`IC_SEED`, 20 ICs). A held-out
batch (`TEST_IC_SEED`, 40 ICs) is reserved for final reporting only.

---

## 2. Files

| File | Role | Editable |
|---|---|---|
| `prepare.py` | The task: model compilation, fixed constants (timing, success thresholds, seeds, IC ranges), `build_ics`, the frozen evaluation cost `EVAL_Q`, and the ground-truth scorer `score_controller`. | **No** |
| `assets/` | The vendored standalone cart-pole model. | **No** |
| `model.py` | The controller: `PARAMS`, the `stage_cost` form, the `MPPIController` class, and the `build_controller` factory. | **Yes** |
| `train.py` | Single-run driver: scores the current controller on the validation ICs and prints the composite metric to stdout. | **No** |
| `test.py` | Held-out final evaluation, for reporting only. Never used to decide. | **No** |
| `view_policy.py` | Viewing utility: live viewer, or headless mp4 of the controller. Used to record the per-iteration video. | **No** |
| `record_video.py` | Records this iteration's video: derives the output name from the records, then calls `view_policy.py`. Argument-free. | **No** |

Runtime outputs: `run.log` (git-ignored), and the tracked records `results.tsv`,
`search_journal.md`, `videos/`.

`train.py` prints:

- `val_cartpole_score` — the selection metric (minimize)
- `val_feasible` — the real-time gate (keep only if `True`)
- `val_success_rate` — report (a term of the score)
- `val_mean_cost` — report (a term of the score)
- `val_time_to_upright` — report only, not selected on
- `val_plan_time_ms` — mean per-step planning time, with the budget alongside

---

## 3. What can and cannot be changed

### Frozen — do not change

- `prepare.py` and everything under `assets/`. They define the plant model, the initial conditions, the success definition, the seeds, the episode length, the control rate, and the real-time budget.
- The evaluation protocol, the metric, and the frozen evaluation cost `EVAL_Q`.
- The control period and the decimation. That is the real-time budget, not a tuning knob, and `prepare.py` enforces it regardless.
- `train.py` and `test.py`.
- No new packages or dependencies: use only what the project already provides.
- No loop script anywhere in the repository: **you** are the loop.
- `record_video.py`.

### Free — everything else

Everything not listed above can be changed. 
`model.py` contains the controller and you may change it as far as you think is useful.

The `PARAMS` entries below are a suggested starting point, not the boundary
of the search:

- `horizon`: planning horizon in control steps
- `n_samples`: MPPI rollouts per control step
- `temperature`: the softmax temperature
- `noise_sigma`: the exploration std on the sampled controls
- `w_angle`, `w_cart`, `w_velocity`, `w_control`: the controller cost weights

Larger, structural changes are explicitly in scope. For example, you may:

- redesign `stage_cost` entirely: different error terms, non-quadratic shaping, an energy-based swing-up term, a terminal cost, time-varying weights;
- change the MPPI update itself: covariance adaptation, CEM-style elite selection, control filtering, a different warm-start scheme;
- replace the controller architecture: for instance an energy-shaping swing-up law that hands over to an LQR or PD stabilizer near upright, a hybrid that only invokes MPPI far from upright, or anything else you can justify;
- trade compute for quality in any way that keeps the run feasible.

The only hard interface constraint is that `build_controller()` must keep returning an object with `reset(seed)`, `plan(state) -> float` and `close()`, because `prepare.score_controller` drives it through exactly that interface, one `plan` call per control step, timed against the real-time budget.

Prefer changes with a realistic chance of a substantial improvement. 
Avoid tiny parameter nudges until a promising controller family has been found.

### Determinism

Everything is deterministic except `mean_plan_time_ms`, which is wall-clock and carries mild machine noise.

---

## 4. Setting Up a New Experiment

Work through these steps with the user.

1. **Agree a run tag** (e.g. `exp01`, or a date). The branch is `cartpole_tuning/<tag>` and must not already exist; create it from the current main branch with `git checkout -b cartpole_tuning/<tag>`.
2. **Read the in-scope files** in full: this `PROGRAM.md`, `prepare.py`, and `model.py`.
3. **Initialize the records**: create `results.tsv` containing only the header row; reset `search_journal.md` so it holds no entries from previous experiments and its iteration count starts again at `0`; clear any `videos/` directory carried over from a previous experiment.
4. **Verify the plant** with `uv run python prepare.py`. It compiles the model, builds the validation ICs and re-measures the zero-control cost against the frozen `FAIL_COST`; it aborts if they disagree. A campaign must not start on a plant that no longer matches the constant its metric is scaled by.
5. **Confirm** all of the above before the first run.

---

## 5. The Experiment Loop

One iteration:

1. Check the Git state (active branch, current commit).
2. **Iteration 0 is always the baseline**: run `train.py` with `model.py` exactly as the branch starts, with no change, so later candidates have a clear reference. For every later iteration, make **one** experimental change to `model.py` and commit it before logging the result.
3. Run it and read the metric out of the log:

   ```bash
   uv run python train.py > run.log 2>&1
   ```

4. Decide `keep` or `discard`:
   - if `val_feasible` is `False`, **discard** it because it is not a real-time controller;
   - otherwise keep it only if `val_cartpole_score` **decreased** versus the current best. There is nothing else to check: one metric, one comparison.
5. Append this iteration's row to `results.tsv` (the recorder reads the iteration number and status from it).
6. Record the video for this iteration (Section 6).
7. Write this iteration's `search_journal.md` entry, including what the video shows.
8. Optionally run `test.py` to monitor `test_cartpole_score` and record it. `test.py` cannot be run to decide keep/discard.
9. If the iteration is a `discard`, reset the repository to the current best kept commit before starting the next candidate.
10. Continue with the next iteration unless a real blocker requires a decision from the user.

---

## 6. Per-Iteration Video

**Every** iteration, including the baseline, records a video of that iteration's controller. 
The videos are the qualitative record of the search: played in order, they show how the behavior changed from the default configuration to the final one, which the metric alone cannot convey.

Record it after the run, with the controller code that produced the result still in place:

```bash
uv run python record_video.py
```

Videos are stored in `videos/` as `iter_<NN>_<status>.mp4`, where `<NN>` is the iteration number and `<status>` is `baseline`, `keep` or `discard`.

The renderer replays the first 3 validation ICs with the same per-IC sampler seeds the scorer uses, so every video is directly comparable to every other one and to the scored run. 
Do not change its framing, its IC selection, or its episode count between iterations, that comparability is the point.

The recorder also leaves a 5x3 contact sheet at `checkpoints/video_grid.png` (git-ignored) for the qualitative note.

`videos/` is tracked by Git and committed with the iteration it belongs to.

---

## 7. Logging Results

### `results.tsv`

Tab-separated (not comma-separated), tracked by Git, one row per completed iteration, with a header row:

```text
iter	commit	cartpole_score	feasible	success_rate	mean_cost	time_to_upright	plan_time_ms	test_cartpole_score	test_success_rate	test_mean_cost	test_time_to_upright	status	video	description
```

1. `iter`: the iteration number, matching the video filename;
2. `commit`: the short Git commit hash (~7 chars);
3. `cartpole_score`: the validation selection metric (minimize);
4. `feasible`: `True` / `False`, the real-time gate; `False` is always a discard;
5. `success_rate`: the held-upright fraction (report, a term of the score);
6. `mean_cost`: the integrated frozen quadratic cost (report, a term of the score);
7. `time_to_upright`: mean seconds to settle upright (report only);
8. `plan_time_ms`: mean per-step planning time (report; drives `feasible`);
9. `test_cartpole_score`: the held-out selection metric, from `test.py` if run, otherwise `NA`;
10. `test_success_rate`: from `test.py` if run, otherwise `NA`;
11. `test_mean_cost`: from `test.py` if run, otherwise `NA`;
12. `test_time_to_upright`: from `test.py` if run, otherwise `NA`;

`test.py` reports the held-out score and every term of it, so record all of them.
Recording only a term would leave the held-out result incomparable with every
validation number in this file, and the score cannot be reconstructed from a term
afterwards.
13. `status`: `keep` or `discard`;
14. `video`: the path of this iteration's mp4;
15. `description`: a short explanation of what the iteration changed.

If a run crashes with no valid result, record `cartpole_score=inf`, `success_rate=0`, `feasible=NA`,
`status=discard`, and a short crash description.

### `search_journal.md`

Explanatory, not a terse ledger. After every completed iteration write short but explicit sentences stating:

- what was changed in `model.py`;
- why, meaning the hypothesis behind the change;
- what happened, including the key metric and the feasibility flag;
- what the video shows qualitatively (e.g. "swings up in one pump but overshoots and drifts left before settling");
- whether the iteration was kept or discarded, and what to try next.

A reader should be able to follow the reasoning of the search without inferring it from Git diffs.

---

## 8. Commit Rules

- Each non-baseline iteration is committed after the code change and before the result is recorded. Every kept non-baseline iteration must exist as a commit.
- The iteration's `results.tsv` row, `search_journal.md` entry, and `videos/iter_<NN>_*.mp4` are committed together with it.
- If an iteration is a `discard`, the search must not continue from that code state: reset to the best kept commit before starting the next candidate.
- Commit messages are short and descriptive, e.g. `raise horizon to 60` or `add terminal angle cost`.
- The baseline may remain uncommitted if it matches the branch's starting state, but its video and records are still committed.

The search should always have a clear notion of the current best kept commit, and new candidates branch logically from it, not from the latest discarded attempt.

---

## 9. Suggested Search Strategy

1. First find a regime that swings up reliably while staying feasible: trade `horizon` and `n_samples` against planning time, and balance the swing-up (angle) weight against the stabilization (cart, velocity, effort) weights.
2. Once the success rate is high, spend iterations lowering `mean_cost` and `time_to_upright` without breaking feasibility.
3. Repeat: explore materially different ideas — including structural changes to the cost, the optimizer, or the controller architecture — then refine only the candidates that show clear promise.
