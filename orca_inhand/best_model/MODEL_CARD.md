# Best Model — Orcahand In-Hand Reorientation (exp02)

- **Commit:** `96139d1`
- **Iteration:** 0 (baseline)
- **Status:** current best (first entry)
- **Checkpoint:** seed-A (3742) `model_399.pt` → `best_model/model.pt`
- **Video:** `best_model/policy.mp4`

## Configuration (relative to baseline)

None — this is the unchanged baseline `model.py` / `train.py`.

- **Reward:** `reorient` Gaussian (std 0.25, weight 1.0) + `keep_held` Gaussian (std 0.04, weight 0.5) + `action_rate_l2` (weight -0.05); `reorient_reach` L1 lever off (weight 0.0).
- **Observations:** joint_pos, joint_vel, cube_pos_rel, cube_quat, cube_ang_vel, target_yaw, yaw_err, last_action.
- **PPO:** lr 1e-3 (adaptive, desired_kl 0.01), gamma 0.99, lam 0.95, entropy_coef 0.005, clip 0.2, 5 epochs, 4 minibatches; net (512,256,128) elu, obs_normalization on; ClampedLogStdGaussian init_std 0.5, log_std ∈ [-4, 1].

## Validation metrics (3-seed mean ± s.e.)

| metric | value |
|---|---|
| **reorient_score** (selection) | **0.310069 ± 0.038934** |
| — seed A (3742) | 0.335641 |
| — seed B (101) | 0.233587 |
| — seed C (202) | 0.360979 |
| orient_rmse | 0.211240 |
| hold_err | 0.176960 |
| drop_rate | 0.069987 |
| success_rate | 0.811116 |
| settle_time | 0.114932 s |
| action_slew | 0.096140 (≈2.40 rad/s) |

## Behavior

Reorients the cube toward the target yaws and holds it fairly well (success ≈ 81%, hold error ≈ 0.18 rad ≈ 10°). Drops on ≈7% of episodes. The score is dominated by the whole-trajectory reorientation RMS error (0.21 rad), i.e. transient reorientation error rather than steady-state hold error.
