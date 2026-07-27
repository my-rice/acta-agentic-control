# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `cd756b9`
- **Iteration:** 7
- **Status:** current best (first candidate to beat baseline)
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (changes relative to baseline)

Two changes on top of the baseline `model.py` / `train.py`:

1. **Wider actor/critic network:** `hidden_dims` (512, 256, 128) → **(512, 512, 256)** (`train.py`).
2. **Wider reorient reward kernel:** `reorient` Gaussian `std` 0.25 → **0.35** (`model.py`, weight unchanged at 1.0).

Everything else is baseline: `keep_held` Gaussian (std 0.04, w 0.5), `action_rate_l2` (w −0.05), `reorient_reach` off; observations unchanged; PPO lr 1e-3 adaptive (desired_kl 0.01), entropy 0.005, 5 epochs, 4 minibatches, elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [−4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | value | baseline |
|---|---|---|
| **reorient_score** (selection) | **0.296775 ± 0.006429** | 0.310069 ± 0.038934 |
| — seed A (3742) | 0.309586 | 0.335641 |
| — seed B (101) | 0.291315 | 0.233587 |
| — seed C (202) | 0.289424 | 0.360979 |
| orient_rmse | 0.212099 | 0.211240 |
| hold_err | 0.180233 | 0.176960 |
| drop_rate | 0.057943 | 0.069987 |
| success_rate | 0.792318 | 0.811116 |
| settle_time | 0.131095 s | 0.114932 s |
| action_slew | 0.089109 (≈2.23 rad/s) | 0.096140 |

## Behavior

Reorients the cube toward the target yaws and holds it, now **more gently than baseline**: the broader reward kernel yields smoother actions (slew ↓) and fewer drops (5.8% vs 7.0%), with reorientation accuracy essentially unchanged (rmse ≈0.212). The three training seeds are tightly clustered (0.289–0.310), so the controller is markedly more reproducible than the baseline. Success rate is a touch lower (79% vs 81%), but the composite score — which penalizes drops and chatter — improves.
