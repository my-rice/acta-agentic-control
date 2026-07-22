# Best Model — orca_inhand_tuning/exp01

- **Commit:** 6fafb3b (iter5)
- **Checkpoint:** logs/orcahand_inhand/2026-07-22_17-18-46/model_399.pt (SEED=3742)

## Config (changes relative to baseline)

- `model.py`: `reorient_reward` Gaussian kernel std **0.25 → 0.15** (from iter2).
- `train.py`: actor/critic `hidden_dims` **(512,256,128) → (1024,512,256)** (iter5).

Everything else is baseline.

## Validation metrics (EVAL_SEED=777, 1024 envs)

| metric | value |
|---|---|
| reorient_score (selection) | 0.299657 |
| orient_rmse | 0.217081 |
| hold_err | 0.186086 |
| drop_rate | 0.053711 |
| success_rate | 0.810303 |
| settle_time | 0.112314 |
| action_slew | 0.096219 (2.405 rad/s) |

## Variance guard (train seeds, frozen eval 777)

| seed | reorient_score |
|---|---|
| 3742 | 0.299657 |
| 101 | 0.315862 |
| 202 | 0.270352 |
| **mean** | **0.295290** |

All three seeds beat both the baseline (0.352) and iter2 (per-seed 0.318/0.342/0.306).
Robust improvement. CONFIRMED best.
