# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `d1f5336`
- **Iteration:** 10
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Two changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight unchanged at 1.0).

Everything else is baseline: `keep_held` Gaussian (std 0.04, w 0.5), `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), entropy 0.005, 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter10)** | iter7 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.279362 ± 0.022809** | 0.296775 ± 0.006429 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.286502 | 0.309586 | 0.335641 |
| — seed B (101) | 0.236773 | 0.291315 | 0.233587 |
| — seed C (202) | 0.314811 | 0.289424 | 0.360979 |
| orient_rmse | 0.211654 | 0.212099 | 0.211240 |
| hold_err | 0.177872 | 0.180233 | 0.176960 |
| drop_rate | 0.043620 | 0.057943 | 0.069987 |
| success_rate | 0.790120 | 0.792318 | 0.811116 |
| settle_time | 0.144530 s | 0.131095 s | 0.114932 s |
| action_slew | 0.080293 (≈2.01 rad/s) | 0.089109 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws and holds it with a **gentle, low-drop grip**: the broad reward kernel yields a smooth non-saturating gradient, so the hand reorients without grabbing hard. Drops are down to 4.4% (from the baseline's 7.0%) and actions are the smoothest of any candidate (slew ≈2.0 rad/s vs baseline 2.4), while reorientation accuracy is unchanged (rmse ≈0.212). Cumulative gain over baseline: **reorient_score 0.310 → 0.279 (−10%)**, driven almost entirely by fewer drops and less chatter. Remaining weaknesses: settle is slightly slower than baseline, and one training seed (C) still runs a bit hotter on rmse, so seed-to-seed variance is moderate.
