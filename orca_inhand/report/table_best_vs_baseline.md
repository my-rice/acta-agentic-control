# Best model vs baseline

Iteration 3 — `action_rate_l2` reward weight −0.05 → −0.10 (single change). Validation at EVAL_SEED=777, default SEED=3742.

| Metric | Baseline | Best (iter 3) | Change | Better? |
|---|---:|---:|---:|:--:|
| reorient_score (composite) | 0.3476 | 0.2863 | +17.7% | ✓ |
| orient_rmse | 0.2276 rad | 0.2067 rad | +9.2% | ✓ |
| hold_err | 0.2017 rad | 0.1687 rad | +16.4% | ✓ |
| drop_rate | 0.0879 | 0.0576 | +34.4% | ✓ |
| success_rate | 0.7598 | 0.8381 | +10.3% | ✓ |
| settle_time | 0.1186 s | 0.1103 s | +7.0% | ✓ |
| action_slew | 0.1073 | 0.0730 | +31.9% | ✓ |

**Variance guard:** confirm seed 101 → reorient_score = 0.2601 (baseline-level at seed 101 is ~0.35), so the win is not seed luck.
