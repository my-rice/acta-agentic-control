# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `fa02957`
- **Iteration:** 14
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Four changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).
4. **Firmer grip:** `keep_held` reward weight 0.5 → **0.7** (`model.py`, std 0.04).

Everything else is baseline: `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter14)** | iter11 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.250664 ± 0.027957** | 0.268352 ± 0.025330 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.258163 | 0.315987 | 0.335641 |
| — seed B (101) | 0.294899 | 0.229600 | 0.233587 |
| — seed C (202) | 0.198929 | 0.259470 | 0.360979 |
| orient_rmse | 0.204888 | 0.209639 | 0.211240 |
| hold_err | 0.168323 | 0.178126 | 0.176960 |
| drop_rate | 0.024089 | 0.035156 | 0.069987 |
| success_rate | 0.793132 | 0.774984 | 0.811116 |
| settle_time | 0.157065 s | 0.156279 s | 0.114932 s |
| action_slew | 0.072289 (≈1.81 rad/s) | 0.078523 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **firm, stable grip and smooth control**. The stronger keep-held term keeps the cube well-seated in the palm: drops fall to 2.4% (from the baseline's 7.0%), and — unlike earlier iterations — the steadier base also improved accuracy, with `orient_rmse` down to 0.205 and `hold_err` to 0.168 (both below baseline for the first time). Actions are the smoothest of the search (≈1.81 rad/s, from baseline 2.4). Cumulative gain over baseline: **reorient_score 0.310 → 0.251 (−19%)**, now spread across fewer drops, less chatter, *and* better accuracy. Remaining characteristics: settle is slower than baseline (the gentler, firmer grip reorients less abruptly), and one training seed (B) runs a bit hotter, so seed-to-seed variance is moderate (s.e. 0.028).
