# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `1453133`
- **Iteration:** 20 (final)
- **Status:** current best — final deliverable
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Five changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).
4. **Firmer grip:** `keep_held` reward weight 0.5 → **1.45** (`model.py`, std 0.04).
5. **Stronger smoothness penalty:** `action_rate_l2` weight −0.05 → **−0.1** (`model.py`).

Everything else is baseline: `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter20)** | iter18 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.193033 ± 0.023077** | 0.204642 ± 0.016243 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.161830 | 0.213105 | 0.335641 |
| — seed B (101) | 0.179182 | 0.227572 | 0.233587 |
| — seed C (202) | 0.238086 | 0.173248 | 0.360979 |
| orient_rmse | 0.173057 | 0.178204 | 0.211240 |
| hold_err | 0.117036 | 0.129924 | 0.176960 |
| drop_rate | 0.005859 | 0.009114 | 0.069987 |
| success_rate | 0.900960 | 0.872315 | 0.811116 |
| settle_time | 0.126400 s | 0.131690 s | 0.114932 s |
| action_slew | 0.047055 (≈1.18 rad/s) | 0.057743 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **firm, stable grip and very smooth, deliberate finger motion**. Doubling the action-rate penalty made the policy move steadily rather than jerkily, which on this contact-rich task yields cleaner contacts and a more stable cube — so smoothness and accuracy improved together rather than trading off. The cube almost never drops (0.6%, from the baseline's 7.0%), success reaches **90%** (baseline 81%), reorientation is accurate (rmse 0.173 vs 0.211, hold_err 0.117 vs 0.177), and control is the smoothest of the search (≈1.18 rad/s vs baseline 2.40). settle_time (0.126 s) is essentially on par with baseline (0.115 s). Cumulative gain over baseline: **reorient_score 0.310 → 0.193 (−38%)**, improving every component of the score plus success. Remaining weakness: one training seed (C, 0.238) lags the other two (~0.16–0.18), so seed-to-seed variance is moderate (s.e. 0.023).
