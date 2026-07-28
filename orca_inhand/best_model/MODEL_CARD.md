# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `b1c4212`
- **Iteration:** 18
- **Status:** current best
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Four changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.40** (`model.py`, weight 1.0).
3. **Higher exploration:** `entropy_coef` 0.005 → **0.01** (`train.py`).
4. **Firmer grip:** `keep_held` reward weight 0.5 → **1.45** (`model.py`, std 0.04).

Everything else is baseline: `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | **best (iter18)** | iter16 | baseline |
|---|---|---|---|
| **reorient_score** (selection) | **0.204642 ± 0.016243** | 0.227495 ± 0.009279 | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.213105 | 0.241229 | 0.335641 |
| — seed B (101) | 0.227572 | 0.209819 | 0.233587 |
| — seed C (202) | 0.173248 | 0.231438 | 0.360979 |
| orient_rmse | 0.178204 | 0.198947 | 0.211240 |
| hold_err | 0.129924 | 0.158942 | 0.176960 |
| drop_rate | 0.009114 | 0.010417 | 0.069987 |
| success_rate | 0.872315 | 0.806885 | 0.811116 |
| settle_time | 0.131690 s | 0.162837 s | 0.114932 s |
| action_slew | 0.057743 (≈1.44 rad/s) | 0.060438 | 0.096140 |

## Behavior

Reorients the cube toward the target yaws with a **firm, stable grip, smooth control, and — now — clearly better accuracy and success than baseline**. The strong keep-held term (weight 1.45, its swept optimum) keeps the cube securely seated, so it almost never drops (0.9%, from the baseline's 7.0%), and a steady base lets it rotate precisely: `orient_rmse` 0.178 (from 0.211) and `hold_err` 0.130 (from 0.177), with success up to **87.2%** (baseline 81.1%). Actions are the smoothest of the search (≈1.44 rad/s, from 2.4). settle_time (0.132 s) is now only slightly above baseline (0.115 s) — the earlier settle regression largely closed. The three training seeds are consistent (0.173–0.228). Cumulative gain over baseline: **reorient_score 0.310 → 0.205 (−34%)**, spread across far fewer drops, much less chatter, better accuracy, and higher success — with settle roughly on par.
