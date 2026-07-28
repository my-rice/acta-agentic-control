# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `1d42345`
- **Iteration:** 16
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Four changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).
4. **Firmer grip:** `keep_held` reward weight 0.5 → **1.3** (`model.py`, std 0.04).

Everything else is baseline: `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter16)** | iter15 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.227495 ± 0.009279** | 0.240706 ± 0.006957 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.241229 | 0.229081 | 0.335641 |
| — seed B (101) | 0.209819 | 0.253139 | 0.233587 |
| — seed C (202) | 0.231438 | 0.239899 | 0.360979 |
| orient_rmse | 0.198947 | 0.208360 | 0.211240 |
| hold_err | 0.158942 | 0.171595 | 0.176960 |
| drop_rate | 0.010417 | 0.011719 | 0.069987 |
| success_rate | 0.806885 | 0.786540 | 0.811116 |
| settle_time | 0.162837 s | 0.172227 s | 0.114932 s |
| action_slew | 0.060438 (≈1.51 rad/s) | 0.068759 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **firm, highly stable grip and very smooth control**. The strong keep-held term keeps the cube securely seated in the palm, so drops are rare (1.0%, from the baseline's 7.0%) and the actions are the gentlest of the whole search (≈1.51 rad/s, from baseline 2.4). Accuracy is now clearly better than baseline too (rmse 0.199 vs 0.211, hold_err 0.159 vs 0.177) — a steadier cube gives a cleaner platform to rotate on — and success (80.7%) is back near baseline (81.1%). The three training seeds are tightly clustered (0.210–0.241, s.e. 0.009), so the controller is highly reproducible. Cumulative gain over baseline: **reorient_score 0.310 → 0.227 (−27%)**, spread across far fewer drops, much less chatter, and better accuracy. Main trade-off: the gentle grip reorients less abruptly, so settle_time is slower than baseline (0.163 s vs 0.115 s); this is a reported metric, not part of the selection score.
