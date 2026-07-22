# Best Model — orca_inhand_tuning/exp01

- **Commit:** 184e388 (iter2)
- **Checkpoint:** logs/orcahand_inhand/2026-07-22_14-05-35/model_399.pt (SEED=3742)

## Config (changes relative to baseline)

`model.py`: `reorient_reward` Gaussian kernel std **0.25 → 0.15** (sharper reward
near the target yaw). Everything else unchanged from baseline. `train.py` unchanged.

## Validation metrics (EVAL_SEED=777, 1024 envs)

| metric | value |
|---|---|
| reorient_score (selection) | 0.317950 |
| orient_rmse | 0.220616 |
| hold_err | 0.187929 |
| drop_rate | 0.064453 |
| success_rate | 0.803955 |
| settle_time | 0.115190 |
| action_slew | 0.109602 (2.740 rad/s) |

## Variance guard (train seeds, frozen eval 777)

| seed | reorient_score |
|---|---|
| 3742 | 0.317950 |
| 101 | 0.342345 |
| 202 | 0.306061 |
| **mean** | **0.322119** |

All three seeds beat the baseline (0.352327); improvement is robust. CONFIRMED.
