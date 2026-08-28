# Pre-registration — fixed-parameter-space baselines

> **⚠️ Amendment — the `cartpole` arm was re-registered on 2026-08-27.** The
> original cartpole arm was scored under a lexicographic rule (feasible gate, then
> max `success_rate`, then min `mean_cost`, then min `time_to_upright`). That rule
> was replaced by the single metric `cartpole_score` (mean seconds per IC outside
> the success tolerance), which is on a different scale and **not** comparable with
> the retired numbers. §4's cartpole space is unchanged — same six parameters, same
> bounds, same bases — so only the metric, the direction and the comparison target
> are re-registered here. The retired sweep data and the `baselines.py` that
> produced it are preserved at tag `archive/baselines-exp01-lexicographic`; the
> retired agent campaign at tag `archive/cartpole_tuning-exp01`.
>
> **Deviation from the rule below:** a re-registration should take a new branch,
> but this amendment reuses `baselines/exp01` by decision, so that branch now holds
> only the `cartpole_score` campaign. The two tags above are the record of what it
> replaced. The `orca` and `orca_inhand` arms are untouched by this amendment and
> their data on this branch is the original sweep.

Committed **before** any baseline sweep was run. The search spaces, bound rule,
budget and selection rule below are fixed at this commit and must not be edited
once a sweep has started. Any later change is a new pre-registration with a new
branch, not an amendment.

## 1. Question

How much of each control task's achievable improvement is reachable by parametric
search inside a declared space, and how much requires structural change to the
controller? The agentic framework is one instrument for reaching the structural
part; the baselines measure the parametric part.

The claim under test: **the agentic framework matches or beats state-of-the-art
parameter search, in fewer evaluations, without a parameter space specified in
advance.**

## 2. Arms

| Arm | Method | Space | Source |
|---|---|---|---|
| `agent` | LLM agent under `PROGRAM.md` | unrestricted (numeric + structural) | existing tuning branches |
| `random` | uniform over `SPACE`, declared scaling | fixed, §4 | this branch |
| `bo` | Optuna 4.9.0 `TPESampler`, `n_startup_trials=10`, `seed=0` | fixed, §4 | this branch |

`random` and `bo` draw from **identical declared distributions** (`baselines.py:optuna_distributions`
and `baselines.py:sample_raw` share `_raw_bounds`), so the only difference between
the two arms is the sampler.

Agent branches used as the comparison target: `cartpole_tuning/exp02` (17
candidates), `orca_tracking_tuning/exp03` (18), `orca_inhand_tuning/exp04` (21).

## 3. Bound rule

Positive scale-free parameters are log-uniform over **`[base/K, base·K]` with
K = 8**. K = 8 is the smallest width covering the largest winning multiplicative
move in the existing records (`desired_kl` 0.01 → 0.06, 6×); K = 4 would exclude
known winners and make the baseline a strawman, K = 16 would spend half the
budget on obviously dead regions.

Three declared exceptions:

- **Discount factor** `gamma` is sampled log-uniformly in `1 − γ` over
  `γ ∈ [0.90, 0.997]`, the standard transform for a horizon parameter.
- **Compute-bearing integers** on cartpole (`horizon`, `n_samples`) are bounded by
  the 20 ms real-time budget rather than by K: `base/K … base·K` would put most of
  the budget on points that are infeasible by construction. Ranges are
  `horizon ∈ [15, 160]`, `n_samples ∈ [48, 1024]`.
- **Levers whose baseline is exactly 0** (`track_reach`, `reorient_reach`) have no
  multiplicative neighbourhood. They are parametrised as a *magnitude* in
  `logU[0.02, 4]` with fixed negative sign. Against a primary reward weight of 1.0,
  a magnitude of 0.02 is a 50:1 ratio and functionally off, so the range spans
  "disabled" to "dominant" and **"enable the L1 term" — an actual agent `keep` on
  `orca` — is inside the baselines' reach**.

## 4. Search spaces

**d = 6 on every task.** At 60 candidates that is 10 evaluations per dimension, the
conventional operating point for model-based optimisation. Holding d fixed across
tasks keeps the baselines' difficulty constant, so the cross-task comparison is clean.

Authoritative definition: `SPACES` in `baselines.py`. Reproduce with
`python baselines.py space --task <task>`.

### cartpole — `model.PARAMS`, metric `cartpole_score` (minimise), deterministic

| param | base | low | high | scale |
|---|---|---|---|---|
| `horizon` | 40 | 15 | 160 | int-log |
| `n_samples` | 256 | 48 | 1024 | int-log |
| `temperature` | 0.5 | 0.0625 | 4.0 | log |
| `noise_sigma` | 1.0 | 0.125 | 8.0 | log |
| `w_cart` | 1.0 | 0.125 | 8.0 | log |
| `w_velocity` | 0.1 | 0.0125 | 0.8 | log |

Excluded: `w_angle` and `w_control`. The MPPI softmax has an exact scale
degeneracy — multiplying every cost weight and `temperature` by *c* is the identity
map — so with `temperature` free one weight **must** be pinned or a dimension is
spent on a flat ridge. `w_angle` is the natural choice as the reference scale.
`w_control` at 0.01 against `w_angle` 10 contributes ~0.1% of the cost.

### orca — metric `track_score` (minimise), seeds {3742, 101, 202}

| param | base | low | high | scale | target |
|---|---|---|---|---|---|
| `desired_kl` | 0.01 | 0.00125 | 0.08 | log | `config_pars` |
| `gamma` | 0.99 | 0.90 | 0.997 | log(1−γ) | `config_pars` |
| `entropy_coef` | 0.005 | 0.000625 | 0.04 | log | `config_pars` |
| `track_pos_std` | 0.15 | 0.01875 | 1.2 | log | reward `track_pos.std` |
| `hand_kd` | 0.1 | 0.0125 | 0.8 | log | `model.HAND_KD` |
| `track_reach` | 0.0 | 0.02 | 4.0 | log, negated | reward `track_reach.weight` |

### orca_inhand — metric `reorient_score` (minimise), seeds {3742, 101, 202}

| param | base | low | high | scale | target |
|---|---|---|---|---|---|
| `reorient_std` | 0.25 | 0.03125 | 2.0 | log | reward `reorient.std` |
| `keep_held_w` | 0.5 | 0.0625 | 4.0 | log | reward `keep_held.weight` |
| `keep_held_std` | 0.04 | 0.005 | 0.32 | log | reward `keep_held.std` |
| `action_rate` | −0.05 | 0.00625 | 0.4 | log, negated | reward `action_rate.weight` |
| `reorient_reach` | 0.0 | 0.02 | 4.0 | log, negated | reward `reorient_reach.weight` |
| `desired_kl` | 0.01 | 0.00125 | 0.08 | log | `config_pars` |

`HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are **frozen** for this task by
`orca_inhand/PROGRAM.md:106` and are deliberately absent.

### Do the declared ranges contain the agent's winners?

Checked before running anything (`report.py attrib --task orca`). On **orca**, all
six keeps moved a lever that is one of the six declared dimensions, and every value
they moved to is inside its declared range:

| agent keep | lever | value | declared range | inside? |
|---|---|---|---|---|
| iter 3 (33.5% of gain) | `desired_kl` | 0.03 | [0.00125, 0.08] | yes |
| iter 2 (26.7%) | `gamma` | 0.95 | [0.90, 0.997] | yes |
| iter 1 (23.8%) | `track_reach` | −1.0 | [0.02, 4] negated | yes |
| iter 9 (9.7%) | `track_pos.std` | 0.35 | [0.01875, 1.2] | yes |
| iter 6 (6.3%) | `desired_kl` | 0.06 | [0.00125, 0.08] | yes |
| iter 12 (0.0%) | `HAND_KD` | 0.02 | [0.0125, 0.8] | yes |

**100% of orca's realised improvement is reachable inside the declared space.** The
orca arm is therefore maximally generous to the baselines, which is why prediction
§8.1 expects them to win there.

`learning_rate` is excluded from both PPO tasks: under `schedule="adaptive"` it is
a warm-start only and `desired_kl` is the real step-size controller, so including
both would make the space partly redundant.

## 5. Budget

Deliberately **not** matched to the agent. Matching would give the samplers ~20
distinct points in a 6-D space, a regime where model-based search is empirically
indistinguishable from random — a strawman. Instead each method gets a budget at
which it is a competent optimiser, and the comparison is made on the
*evaluations-consumed* axis.

| Task | Candidates per method | Runs per candidate | Runs per method | Agent's runs |
|---|---|---|---|---|
| `cartpole` | 60 | 1 | 60 | 17 |
| `orca` | 60 | 3 | 180 | 54 |
| `orca_inhand` | 60 | 3 | 180 | 63 |

The baselines therefore receive roughly **3× the agent's compute**. If the agent
still wins, it wins from behind.

### Repeats

The samplers are stochastic, so a single pool or a single TPE seed is one draw.
On **cartpole only** each arm is repeated **3×** (design seeds 0/1/2 for random,
sampler seeds 0/1/2 for TPE), giving error bars on the one task where they are
affordable — it is CPU-only and off the GPU critical path. Repeats are recorded as
separate method labels (`random`, `random1`, `random2`) and grouped for reporting.

`orca` and `orca_inhand` stay at n=1 per arm. The agent arm is also n=1 on every
task, so the comparison is symmetric in that respect; it is stated as a limitation
rather than corrected, since a repeat costs ~15 h on orca and ~25 h on orca_inhand.

Note that cartpole's *evaluation* is deterministic, so a repeat there varies only
the sampler's draws, not the measurement. On the PPO tasks a repeat would vary
both.

## 6. Selection rule

Identical across all arms, applied once at the end:

> An arm's reported result is the 3-seed mean of its single final selected
> configuration, on seeds {3742, 101, 202}. It counts as an improvement over the
> baseline only if it clears `mean_baseline − sem_baseline` — the same threshold
> `PROGRAM.md` uses.

On **`cartpole`** there are no evaluation seeds: the task is deterministic
(`seeds: None`), so an arm's result is the single held-out evaluation of its
selected configuration. The 3 repeats there re-measure the **wall-clock
feasibility gate**, which can flip near the 20 ms boundary, rather than averaging
a noisy score; the score itself reproduces exactly. `sem_baseline` is 0 on
cartpole, so the improvement threshold degenerates to the baseline value.

This makes the **outcome** comparable without imposing the agent protocol's
**mechanism** on the samplers. The per-row `status` column still records
keep/tie/discard against the arm's own incumbent, so a best-so-far curve can be
read directly off the TSV.

Screening scores are never reported as results. With 60 candidates, the argmin is
optimistically biased by the max-order statistic; the 3-seed confirmation and the
held-out `test.py` metric on the champion are the unbiased numbers.

## 7. Failures

A crashed, timed-out (3× nominal runtime) or NaN trial is recorded with
`status=fail` and is never silently dropped. The sampler is told
`TrialState.FAIL`. Three consecutive failures abort the sweep.

## 8. Predictions

Recorded now, before any baseline run.

1. **`orca`: the baselines match or beat the agent.** All six agent keeps on this
   task were numeric lever changes, and five of the six levers are in the declared
   space. This prediction runs against the claim in §1 and is stated for that reason.
2. **`cartpole`: the baselines plateau below `success_rate` 1.0.** The agent reached
   1.00 via a `stage_cost` rewrite and an MPPI→LQR hybrid, both structural.
3. **`orca_inhand`: the baselines land well short of 0.172.** Agent iterations 0–6
   were all numeric and produced one tie and five discards; ~75% of the realised
   gain came from the delta action interface, which no fixed space here can express.

## 9. Measured noise floor

Established before any sweep, by running the **orca baseline config at the single
seed 3742 six times** (four through `baselines/worker.py`, two through the untouched
`orca/train.py --seed 3742` as a control):

| path | n | mean `track_score` | sd |
|---|---|---|---|
| `worker.py` (2 pruned, 2 stock `save_interval`) | 4 | 0.661845 | 0.013798 |
| untouched `train.py --seed 3742` | 2 | 0.663240 | 0.005025 |
| pooled | 6 | 0.662310 | **0.010945** (range 0.025120) |

Three conclusions, all load-bearing:

1. **Training is not deterministic at a fixed seed.** Re-running seed 3742 does not
   reproduce; the run-to-run sd is ≈ 0.011 on the orca baseline. "Seed" selects an
   initialisation, not a trajectory. The three protocol runs are therefore three
   noisy draws, and `score_sem` measures seed *and* run-to-run variance together.
2. **The protocol's typical noise estimate is nonetheless right.** A 3-run sem
   implied by the measured sd is 0.0063, against a median recorded `score_sem` of
   0.0072 over exp03's 18 iterations. Iteration 0's unusually small 0.00144 was a
   lucky draw, not a systematic underestimate.
3. **But the per-iteration threshold is extremely unstable.** Recorded `score_sem`
   ranges from 0.000049 to 0.050069 across exp03 — a factor of 1000 — because an
   n=3 sd has 2 degrees of freedom. Since the *incumbent's* sem is the accept/reject
   threshold, the protocol's sensitivity varies wildly from iteration to iteration:
   an incumbent that drew a small sem makes the next candidate nearly impossible to
   keep. This is a property of the existing benchmark, not of the baselines, and it
   is reported rather than corrected — changing it would break comparability with the
   agent runs already recorded.

The baseline arms inherit the same noise. With 3 runs per candidate the sem is
≈ 0.006, against a total agent improvement of 0.55 on orca, so the headline
comparison is far above the noise floor; only late-stage fine distinctions are not.

## 10. Verified-inert optimisations

`agent_cfg.save_interval = 10**9` (checkpoint pruning, ~40 MB/run saved) was checked
against the stock value of 50 before adoption: mjlab exports ONNX on save, and a
tracing forward pass could have perturbed the RNG stream and changed training. Two
runs at each setting produced the same distribution (§9, row 1), so the optimisation
does not affect results.

## 11. Known threats

- **Space selection bias.** These ranges were chosen by someone who has already read
  `results.tsv`. The bias runs *against* the claim in §1 — the ranges were widened to
  contain the agent's winning values — which is the conservative direction. Agent
  winners and where they fall inside the declared ranges will be reported.
- **`orca_inhand` exp04 was human-in-the-loop.** Its `search_journal.md` carries a
  `**User feedback.**` line before every iteration, and the delta-interface proposal
  that produced ~75% of the gain came from the user. `orca` exp03 and `cartpole`
  exp01 have no such lines. **Decision: label, do not re-run.** That arm is reported
  as *agentic framework with human-in-the-loop* and is never pooled with the two
  autonomous arms, which carry the autonomy claim on their own. A fully autonomous
  re-run (63 runs, ~9 h) remains the clean fix if a reviewer presses.
- **cartpole's feasibility gate is wall-clock.** `feasible` is
  `mean_plan_time_ms <= 20`, timed with `perf_counter` over 16 MPPI threads, so a
  candidate near the boundary can flip under machine load. The driver's `flock`
  serialises its own trials but cannot stop unrelated load. Mitigation:
  `report.py champion --task cartpole` re-measures the champion 3× and reports the
  spread; any candidate whose worst measurement misses the gate is not eligible.
- **The agent's space strictly contains the baselines'.** The agent may also rewrite
  reward functional forms, add observation terms and change the action interface.
  The baselines search the numeric subspace. This asymmetry is the measurement, not
  a flaw, and is quantified by the attribution table (`report.py`).
- **Information asymmetry.** The agent sees sub-metrics, training logs and videos;
  the samplers see one scalar. This is reported, not equalised — it is part of the
  definition of the method under study.
- **BO resume is not bit-identical.** Replaying history via `add_trial` restores the
  observations but not the sampler's internal RNG position, so a resumed TPE run may
  diverge from an uninterrupted one. TPE is stochastic regardless; runs are not
  claimed to be bit-reproducible across interruptions.
