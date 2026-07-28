# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `f0d7141`
- **Iteration:** 15
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Four changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).
4. **Firmer grip:** `keep_held` reward weight 0.5 → **1.0** (`model.py`, std 0.04).

Everything else is baseline: `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter15)** | iter14 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.240706 ± 0.006957** | 0.250664 ± 0.027957 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.229081 | 0.258163 | 0.335641 |
| — seed B (101) | 0.253139 | 0.294899 | 0.233587 |
| — seed C (202) | 0.239899 | 0.198929 | 0.360979 |
| orient_rmse | 0.208360 | 0.204888 | 0.211240 |
| hold_err | 0.171595 | 0.168323 | 0.176960 |
| drop_rate | 0.011719 | 0.024089 | 0.069987 |
| success_rate | 0.786540 | 0.793132 | 0.811116 |
| settle_time | 0.172227 s | 0.157065 s | 0.114932 s |
| action_slew | 0.068759 (≈1.72 rad/s) | 0.072289 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **firm, very stable grip and the smoothest control of the whole search**. The strong keep-held term keeps the cube securely seated in the palm, so it almost never drops (1.2%, from the baseline's 7.0%) and the actions are gentle (≈1.72 rad/s, from 2.4). Accuracy is slightly better than baseline (rmse 0.208, hold_err 0.172). Because the grip is consistent, the policy is now **highly reproducible across training seeds** (all three within 0.229–0.253; s.e. 0.007, the tightest of the search). Cumulative gain over baseline: **reorient_score 0.310 → 0.241 (−22%)**, spread across far fewer drops, less chatter, and marginally better accuracy. Main trade-off: the firmer, gentler grip reorients less abruptly, so settle_time is slower than baseline (0.172 s vs 0.115 s).
