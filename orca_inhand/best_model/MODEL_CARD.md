# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `aea0e5c`
- **Iteration:** 11
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Three changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight unchanged at 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).

Everything else is baseline: `keep_held` Gaussian (std 0.04, w 0.5), `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter11)** | iter10 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.268352 ± 0.025330** | 0.279362 ± 0.022809 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.315987 | 0.286502 | 0.335641 |
| — seed B (101) | 0.229600 | 0.236773 | 0.233587 |
| — seed C (202) | 0.259470 | 0.314811 | 0.360979 |
| orient_rmse | 0.209639 | 0.211654 | 0.211240 |
| hold_err | 0.178126 | 0.177872 | 0.176960 |
| drop_rate | 0.035156 | 0.043620 | 0.069987 |
| success_rate | 0.774984 | 0.790120 | 0.811116 |
| settle_time | 0.156279 s | 0.144530 s | 0.114932 s |
| action_slew | 0.078523 (≈1.96 rad/s) | 0.080293 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **gentle, very-low-drop grip and the smoothest actions of the search**. Drops are down to 3.5% (from the baseline's 7.0%) and control chatter to ≈1.96 rad/s (from 2.4), while reorientation accuracy is unchanged (rmse ≈0.210). Cumulative gain over baseline: **reorient_score 0.310 → 0.268 (−14%)**, driven almost entirely by fewer drops and less chatter. Remaining characteristics: settle is somewhat slower than baseline (the gentler grip reorients less abruptly), rmse has barely improved from baseline (accuracy is the untouched frontier), and seed-to-seed variance is moderate (seed A now the hotter seed).
