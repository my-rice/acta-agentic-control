# Best Model — orca_inhand_tuning/exp01

- **Commit:** c882c31 (iter0, baseline)
- **Checkpoint:** logs/orcahand_inhand/2026-07-22_13-47-15/model_399.pt (SEED=3742)

## Config (relative to baseline)

Baseline — no changes to `model.py` or `train.py`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

| metric | value |
|---|---|
| reorient_score (selection) | 0.352327 |
| orient_rmse | 0.235619 |
| hold_err | 0.212177 |
| drop_rate | 0.084961 |
| success_rate | 0.743652 |
| settle_time | 0.128096 |
| action_slew | 0.105824 (2.646 rad/s) |

Confirm seeds: pending (baseline is the reference).
