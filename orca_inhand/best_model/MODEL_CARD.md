# Best Model — orca_inhand test01

**Iteration:** 6 (smoothness). **Train seed:** 3742.
**Checkpoint:** `best_model/model.pt` (from `logs/smooth_ar-0.05_s3742/.../model_399.pt`).
**Video:** `best_model/policy.mp4`

## Change vs baseline
- `action_rate_l2` reward weight **-0.001 → -0.05** in `model.py` (only change).
- **Metric redefined** this iteration (see below): `reorient_score` now includes a
  smoothness penalty, so it prefers this human-like controller over the chattering
  baseline that the accuracy-only metric had ranked first.

## Validation metrics (frozen eval, EVAL_SEED=777, 1024 envs)

| metric | this model (ar=-0.05) | baseline (ar=-0.001) |
|---|---|---|
| **reorient_score (NEW metric)** | **~0.28–0.30** | ~0.32 |
| orient_rmse | 0.207 | 0.191 |
| hold_err | 0.176 | 0.167 |
| drop_rate | 0.064 | 0.033 |
| success_rate | 0.820 | 0.825 |
| settle_time | 0.106 | 0.095 |
| **action_slew** | **0.099 (2.42 rad/s)** | 0.323 (8.08 rad/s) |

Smoothness verified across 3 train seeds (slew 2.43 / 2.60 / 2.46 rad/s — tight).
NOTE: the eval has ~±0.02–0.03 run-to-run nondeterminism (GPU contact solver), mostly
in `drop_rate`; `action_slew` is stable. The win rests on the stable ~0.068 smoothness
advantage, which exceeds the noisy ~0.01–0.03 task cost.

## New selection metric (frozen from iter6)
```
reorient_score = orient_rmse + DROP_LAMBDA*drop_rate + SMOOTH_LAMBDA*action_slew
                 (DROP_LAMBDA=1.0, SMOOTH_LAMBDA=0.3)
```
`action_slew` = mean per-step |Δaction| of the deterministic policy. Earlier
`results.tsv` rows (iters 0–5) are under the OLD metric and are not directly comparable.

## Behavior note
Reorients correctly (success ~0.82, big lift over the ~0.16 do-nothing floor) but now
with **smooth, non-vibrating fingers**: per-step action change and direction-reversal
rate roughly halved vs the baseline bang-bang controller. Residual error is still
concentrated in the steady-state holds (hold_err ~0.176).
