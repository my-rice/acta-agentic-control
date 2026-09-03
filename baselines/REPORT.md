# Baseline Campaign Report

> **⚠️ The `cartpole` arm was re-run on 2026-08-27/28.** It had been scored under a
> lexicographic rule (feasible gate, then max `success_rate`, then min `mean_cost`,
> then min `time_to_upright`), replaced by the single metric `cartpole_score` (mean
> seconds per IC outside the success tolerance) per `cartpole/PROGRAM.md`. Every
> cartpole number in this report is from the new campaign and is **not** comparable
> with the retired ones. The retired sweep is preserved at tag
> `archive/baselines-exp01-lexicographic` and the retired agent campaign at
> `archive/cartpole_tuning-exp01`. The `orca` and `orca_inhand` arms are unchanged
> and their numbers are the original sweep.

**Branch:** `baselines/exp01` · **Commit:** `f04d359` · **Date:** 2026-08-20

This report documents the non-agentic baselines built to measure how much of each
control task's achievable improvement is reachable by parametric search alone, as
a control against the agentic tuning framework. It covers the design choices fixed
in `PREREGISTRATION.md` before any sweep was run, and the final results now that
all arms have completed.

---

## 1. Question under test

> **The agentic framework matches or beats state-of-the-art parameter search, in
> fewer evaluations, without a parameter space specified in advance.**

Two non-agentic search methods (`random`, `bo`) were run over a **declared,
pre-registered parameter space** for each of three control tasks, using the same
evaluation path the agent used. The comparison isolates what a competent
parametric optimizer can reach inside a fixed space, versus what the agent
achieved with an unrestricted (numeric + structural) search.

| Arm | Method | Space | Source |
|---|---|---|---|
| `agent` | LLM agent under `PROGRAM.md` | unrestricted (numeric + structural) | existing tuning branches |
| `random` | uniform over declared space | fixed | `baselines/exp01` |
| `bo` | Optuna 4.9.0 `TPESampler`, `n_startup_trials=10`, seed=0 | fixed, identical to `random`'s | `baselines/exp01` |

`random` and `bo` draw from **identical declared distributions**, so the sampler
is the only variable between the two arms.

Agent branches used as the comparison target:

| Task | Agent branch | Candidates (iter 0…N) |
|---|---|---|
| `cartpole` | `cartpole_tuning/exp02` | 17 |
| `orca` | `orca_tracking_tuning/exp03` | 18 |
| `orca_inhand` | `orca_inhand_tuning/exp04` | 21 |

---

## 2. Design choices

### 2.1 Bound rule

Positive, scale-free parameters are sampled **log-uniformly over `[base/K, base·K]`
with K = 8**. K = 8 is the smallest width that still covers the largest winning
multiplicative move seen in the agent's existing records (`desired_kl` 0.01 → 0.06,
a 6× move). K = 4 would have excluded known winners and made the baseline a
strawman; K = 16 would spend half the sampling budget on regions already known to
be dead.

Three declared exceptions to the K = 8 rule:

- **`gamma`** (discount factor) is sampled log-uniformly in `1 − γ` over
  `γ ∈ [0.90, 0.997]` — the standard transform for a horizon parameter.
- **Compute-bearing integers** on `cartpole` (`horizon`, `n_samples`) are bounded
  by the 20 ms real-time budget rather than by K, since `base/K … base·K` would
  spend most of the budget on points that are infeasible by construction.
- **Levers whose baseline is exactly 0** (`track_reach`, `reorient_reach`) have no
  multiplicative neighbourhood, so they're parametrised as a *magnitude* in
  `logU[0.02, 4]` with a fixed negative sign — spanning "disabled" to "dominant."

### 2.2 Search spaces (`d = 6` on every task)

Fixing dimensionality at 6 across all three tasks keeps the cross-task comparison
clean: at 60 candidates that's 10 evaluations per dimension, the conventional
operating point for model-based optimization.

**`cartpole`** — metric `cartpole_score` (minimize), deterministic:

| param | base | low | high | scale |
|---|---|---|---|---|
| `horizon` | 40 | 15 | 160 | int-log |
| `n_samples` | 256 | 48 | 1024 | int-log |
| `temperature` | 0.5 | 0.0625 | 4.0 | log |
| `noise_sigma` | 1.0 | 0.125 | 8.0 | log |
| `w_cart` | 1.0 | 0.125 | 8.0 | log |
| `w_velocity` | 0.1 | 0.0125 | 0.8 | log |

Excluded: `w_angle` (pinned as the MPPI softmax's reference scale — the cost
weights and `temperature` have an exact scale degeneracy, so one weight must be
fixed) and `w_control` (contributes ~0.1% of cost at its default value).

**`orca`** — metric `track_score` (minimize), seeds {3742, 101, 202}:

| param | base | low | high | scale | target |
|---|---|---|---|---|---|
| `desired_kl` | 0.01 | 0.00125 | 0.08 | log | `config_pars` |
| `gamma` | 0.99 | 0.90 | 0.997 | log(1−γ) | `config_pars` |
| `entropy_coef` | 0.005 | 0.000625 | 0.04 | log | `config_pars` |
| `track_pos_std` | 0.15 | 0.01875 | 1.2 | log | reward `track_pos.std` |
| `hand_kd` | 0.1 | 0.0125 | 0.8 | log | `model.HAND_KD` |
| `track_reach` | 0.0 | 0.02 | 4.0 | log, negated | reward `track_reach.weight` |

**`orca_inhand`** — metric `reorient_score` (minimize), seeds {3742, 101, 202}:

| param | base | low | high | scale | target |
|---|---|---|---|---|---|
| `reorient_std` | 0.25 | 0.03125 | 2.0 | log | reward `reorient.std` |
| `keep_held_w` | 0.5 | 0.0625 | 4.0 | log | reward `keep_held.weight` |
| `keep_held_std` | 0.04 | 0.005 | 0.32 | log | reward `keep_held.std` |
| `action_rate` | −0.05 | 0.00625 | 0.4 | log, negated | reward `action_rate.weight` |
| `reorient_reach` | 0.0 | 0.02 | 4.0 | log, negated | reward `reorient_reach.weight` |
| `desired_kl` | 0.01 | 0.00125 | 0.08 | log | `config_pars` |

`HAND_KP`, `HAND_KD`, `HAND_ACTION_SCALE` are frozen for this task
(`orca_inhand/PROGRAM.md:106`) and deliberately excluded. `learning_rate` is
excluded on both PPO tasks — under `schedule="adaptive"` it's a warm-start only,
and `desired_kl` is the real step-size controller.

**Do the declared ranges contain the agent's winners?** Checked before running
anything, via `report.py attrib --task orca`. On `orca`, all six of the agent's
keeps moved a lever inside the six declared dimensions, and every value they
moved to falls inside its declared range — so **100% of orca's realised agent
improvement is reachable inside the declared space.** This makes the `orca` arm
maximally generous to the baselines (prediction: baselines should win there).

### 2.3 Budget

Deliberately **not matched to the agent's candidate count**. Matching would give
the samplers ~20 points in a 6-D space — a regime where model-based search is
empirically indistinguishable from random, a strawman. Instead each method gets a
budget at which it is a competent optimizer, and the comparison is made on the
*evaluations-consumed* axis:

| Task | Candidates/method | Runs/candidate | Runs/method | Agent's runs |
|---|---|---|---|---|
| `cartpole` | 60 | 1 | 60 | 17 |
| `orca` | 60 | 3 | 180 | 54 |
| `orca_inhand` | 60 | 3 | 180 | 63 |

The baselines therefore receive roughly **3× the agent's compute** — if the agent
still wins, it wins from behind.

**Repeats:** cartpole only, 3× per arm (design seeds 0/1/2 for `random`, sampler
seeds 0/1/2 for `bo` → arms `random`/`random1`/`random2`, `bo`/`bo1`/`bo2`), since
it's CPU-only and cheap enough to afford error bars. `orca` and `orca_inhand` stay
at n = 1 per arm (a repeat would cost ~15h / ~25h respectively); the agent arm is
also n = 1 on every task, so the comparison is symmetric in that respect, stated
as a limitation rather than corrected.

### 2.4 Selection rule

Identical across all arms, applied once at the end:

> An arm's reported result is the 3-seed mean of its single final selected
> configuration, on seeds {3742, 101, 202}. It counts as an improvement over the
> baseline only if it clears `mean_baseline − sem_baseline`.

On **`cartpole`** there are no evaluation seeds: the task is deterministic
(`seeds: None`), so an arm's result is the single held-out evaluation of its
selected configuration. The 3 repeats there re-measure the **wall-clock
feasibility gate**, which can flip near the 20 ms boundary, rather than averaging
a noisy score; the score itself reproduces exactly. `sem_baseline` is 0 on
cartpole, so the improvement threshold degenerates to the baseline value.

Screening scores (the argmin over 60 noisy candidates) are **never reported as
results** — with 60 candidates the argmin is optimistically biased by the
max-order statistic. The held-out `report.py champion` re-evaluation, on data the
selection procedure never saw, is the unbiased number.

### 2.5 Measured noise floor

Established before any sweep, by running the orca baseline config at seed 3742
six times (4 via `worker.py`, 2 via untouched `orca/train.py` as a control):
pooled sd = **0.010945** (n=6, range 0.025). Three load-bearing conclusions:

1. Training is **not deterministic at a fixed seed** — "seed" selects an
   initialization, not a trajectory.
2. The protocol's typical sem estimate is right: a 3-run sem implied by the
   measured sd (0.0063) matches the median recorded `score_sem` over the agent's
   own iterations (0.0072).
3. The **per-iteration threshold is unstable**: recorded `score_sem` spans a
   factor of ~1000 across the agent's run, because an n=3 sd has only 2 degrees
   of freedom. This is a property of the existing benchmark, reported rather than
   corrected (correcting it would break comparability with already-recorded agent
   runs).

### 2.6 Implementation safeguards

- **Subprocess per trial**, fresh process every time — buys crash isolation (a
  CUDA OOM can't be caught in-process and would otherwise end a 25h sweep), no
  allocator fragmentation across 180 sequential runs, and every baseline run is
  exactly as fresh a process as every agent run.
- **`trials.jsonl` is the source of truth**; `baseline_results.tsv` is rebuilt
  from it. A kill loses at most the one run in flight (≤9 min).
- **A single `flock`** serializes all trials machine-wide, covering `cartpole`
  too (its `feasible` gate is wall-clock, so a concurrent GPU sweep would inflate
  timings and silently flip the gate).
- **Artifact pruning**: `save_interval = 10**9` suppresses intermediate PPO
  checkpoints (verified inert against the stock value — see `PREREGISTRATION.md`
  §10), cutting per-run disk from ~45 MB to ~6 MB.

---

## 3. Results

All three tasks pass `baselines.py check` (no duplicate records, TSV
re-aggregates to the source-of-truth `trials.jsonl` within float tolerance,
random-arm designs reproduce their declared params).

### 3.1 Screening-level summary

The argmin/argmax over all candidates in each arm — **not** the reported result,
shown here only to characterize the search itself. On `cartpole` the score shown is
the best **feasible** candidate: an infeasible one is a discard regardless of score
(`cartpole/PROGRAM.md`), so the two best infeasible draws — `bo1` iteration 24 at
1.950 s but 29.2 ms/step, and `random2` iteration 51 at 2.022 s but 23.4 ms/step —
are not eligible. A cartpole `keep` means the candidate improved on the arm's running
incumbent, so the keep count is the number of times that incumbent advanced.

| Task | Arm | Keep | Tie | Discard | Best screening score |
|---|---|---|---|---|---|
| `cartpole` | `random` | 4 | — | 56 | 2.7610 (cartpole_score, min) |
| `cartpole` | `random1` | 5 | — | 55 | 3.0770 |
| `cartpole` | `random2` | 4 | — | 56 | 3.0240 |
| `cartpole` | `bo` | 12 | — | 48 | 2.2720 |
| `cartpole` | `bo1` | 6 | — | 54 | 1.9400 |
| `cartpole` | `bo2` | 5 | — | 55 | 2.1440 |
| `orca` | `random` | 5 | — | 55 | 0.1117 (track_score, min) |
| `orca` | `bo` | 10 | 7 | 43 | 0.1079 |
| `orca_inhand` | `random` | 4 | 5 | 51 | 0.2331 (reorient_score, min) |
| `orca_inhand` | `bo` | 2 | 17 | 41 | 0.2148 |

`bo`'s higher keep-rate on `orca` (10 vs 5) is the TPE sampler doing its job —
concentrating candidates near the incumbent once it has enough startup trials. On
`cartpole` the same effect is present but much weaker across repeats (23 keeps over
the three BO searches against 13 over the three random ones), and it is carried
almost entirely by the `bo` arm's 12; `bo1`/`bo2` at 6/5 are barely above random's
4/5/4. The keep count is a count of incumbent advances, so it falls once an arm
finds a good incumbent early, which is what `bo1` and `bo2` did: both were already
at ≈2.5 by iteration 10 and at 2.06/2.14 by iterations 20 and 26, leaving little
room to advance again. `bo`, the one arm that kept 12 times, is the one that started
worst (6.51 at iteration 10) and had the most ground to cover. `orca_inhand`'s `bo` keep-rate is lower but its tie-rate is
much higher, consistent with prediction 3 below (a flatter landscape within the
declared space).

### 3.2 Held-out champion evaluation — the reported result

Each arm's single best candidate (by screening score) re-evaluated on the
**held-out** test batch, 3 repeats where applicable. This is the number that
counts.

**`cartpole`** — metric `test_cartpole_score` (min, seconds outside tolerance per
IC), on the 40 held-out ICs. `success_rate`, `mean_cost` and `plan_ms` are reported
but never selected on:

| Arm | test_cartpole_score | test_success_rate | mean_cost | plan_ms (mean of 3) | feasible |
|---|---|---|---|---|---|
| agent (iter 13) | **1.8090** | 1.0000 | 7.5209 | 14.88 † | ✅ |
| `random` (iter 38) | 3.1555 | 0.9250 | 8.5666 | 8.20 | ✅ 3/3 |
| `random1` (iter 43) | 3.0110 | 1.0000 | 8.8198 | 12.97 | ✅ 3/3 |
| `random2` (iter 20) | 3.0385 | 0.6250 | 9.8373 | 6.45 | ✅ 3/3 |
| `bo` (iter 56) | 2.1945 | 0.8000 | 8.2077 | 10.39 | ✅ 3/3 |
| `bo1` (iter 45) | **1.9800** | 1.0000 | 8.0092 | 16.15 | ✅ 3/3 |
| `bo2` (iter 26) | 2.0840 | 0.9250 | 8.6534 | 8.18 | ✅ 3/3 |

† The agent's `results.tsv` records no held-out plan time; 14.88 ms is its
validation figure, which cleared the same gate.

Arm means: `random` **3.0683**, `bo` **2.0862**, against the agent's **1.8090**. The
agent beats all six baseline searches individually, and the best of the six (`bo1`,
1.9800) by 0.171 s per IC. Every repeat reproduced its score exactly (spread
0.0000 across all 18), confirming the evaluation is deterministic; the 3 repeats
buy only the feasibility re-measure, and all 18 cleared the 20 ms gate with the
largest margin consumed by `bo1` at 16.15 ms.

Note that `success_rate` no longer tracks the selection metric: `random1` ships
1.0000 success at score 3.0110, while `bo`'s 0.8000-success champion scores better
at 2.1945. `cartpole_score` counts *how long* the pole was out of tolerance, so it
separates configurations that the old binary success gate rated identically — which
is why the metric was changed.

**`orca`** — metric `test_track_rmse`, `track_score` (min), single seed-A repeat:

| Arm | test_track_rmse | track_score |
|---|---|---|
| agent (iter 12) | 0.088817 | — |
| `random` (iter 33) | 0.087529 | 0.109486 |
| `bo` (iter 45) | 0.084397 | 0.105637 |

**`orca_inhand`** — metric `test_orient_rmse`, `reorient_score` (min), single
seed-A repeat:

| Arm | test_orient_rmse | reorient_score |
|---|---|---|
| agent (iter 12) | 0.162172 | — |
| `random` (iter 17) | 0.252963 | 0.270739 |
| `bo` (iter 41) | 0.239593 | 0.304682 |

---

## 4. Predictions vs. outcomes

Recorded in `PREREGISTRATION.md` §8, before any sweep was run:

| # | Prediction | Outcome |
|---|---|---|
| 1 | `orca`: baselines match or beat the agent (declared space contains 100% of the agent's realised gain) | **Confirmed.** `bo`'s held-out `test_track_rmse` (0.0844) beats the agent's (0.0888); `random` (0.0875) is close behind. |
| 2 | `cartpole`: baselines plateau below `success_rate` 1.0 (agent needed a `stage_cost` rewrite + MPPI→LQR hybrid, both structural) | **Confirmed in substance, not as worded.** The prediction was registered against `success_rate`, and by that measure it fails: `random1` and `bo1` both reach 1.0000. Under the metric actually in force, `cartpole_score`, every baseline arm lands short of the agent (best 1.9800 vs 1.8090; arm means 2.0862 and 3.0683), so the conclusion the prediction was reaching for holds. The agent's margin does come from structure outside the declared space — an energy-shaping term, a cart barrier, state-gated exploration noise and an adaptive softmax temperature (`exp02` iterations 2, 5, 10, 11) — though not the `stage_cost`-rewrite-plus-LQR-hybrid route the prediction named. |
| 3 | `orca_inhand`: baselines land well short of 0.172 (~75% of the agent's gain came from a delta-action interface, structural) | **Confirmed.** Best `bo` `reorient_score` is 0.3047, `random` 0.2707 — both well above (worse than) the agent's held-out `test_orient_rmse` of 0.1622, consistent with most of the gain being outside the declared numeric space. |

---

## 5. Known threats (carried from `PREREGISTRATION.md` §11)

- **Space selection bias**: ranges were chosen by someone who had already read
  `results.tsv` — biased toward containing the agent's winners, which is the
  conservative direction for the claim being tested.
- **`orca_inhand` exp04 was human-in-the-loop** (its `search_journal.md` records
  user feedback before every iteration, including the delta-interface idea that
  produced ~75% of the gain). It is labeled *agentic framework with
  human-in-the-loop* and never pooled with the two autonomous arms.
- **`cartpole`'s feasibility gate is wall-clock** (`mean_plan_time_ms ≤ 20`), so a
  candidate near the boundary can flip under machine load; the champion
  re-evaluation re-measures 3× and reports the spread (see §3.2 — all reported
  champions cleared the gate on all 3 repeats).
- **The agent's space strictly contains the baselines'** — it can rewrite reward
  functional forms, add observation terms, change the action interface. This
  asymmetry is the measurement, not a flaw.
- **Information asymmetry** — the agent sees sub-metrics, training logs, videos;
  the samplers see one scalar.
- **BO resume is not bit-identical** — replaying history via `add_trial` restores
  observations but not the sampler's internal RNG position, so a resumed TPE run
  may diverge from an uninterrupted one (this campaign's `orca_inhand` `bo` arm
  was resumed once across the laptop→gea move for `random`, not `bo`, so `bo` is
  unaffected).

---

## 6. Data provenance

| Task | Records | Integrity check |
|---|---|---|
| `cartpole` | 360 run records / 360 TSV rows (6 arms × 60) | ✅ OK |
| `orca` | 360 run records / 120 TSV rows (2 arms × 60 × 3 seeds) | ✅ OK |
| `orca_inhand` | 360 run records / 120 TSV rows (2 arms × 60 × 3 seeds) | ✅ OK |

Raw data: `baselines/results/<task>/{trials.jsonl,baseline_results.tsv,champion.log}`.
Full config: `baselines/PREREGISTRATION.md`, `baselines/baselines.py:SPACES`.
