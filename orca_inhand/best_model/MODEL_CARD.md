# Best Model — orca_inhand_tuning/exp01

- **Commit:** 1b96eb3
- **Iteration:** 0 (baseline)
- **Checkpoint:** `model_399.pt` (default SEED=3742, scored at EVAL_SEED=777)

## Config (relative to baseline)

Baseline — `model.py` and `train.py` unchanged.

- Reward: `reorient` (Gaussian, std=0.25, w=1.0), `keep_held` (Gaussian, std=0.04, w=0.5), `action_rate_l2` (w=-0.05), `reorient_reach` L1 (w=0.0, disabled).
- Observations: joint_pos/vel, cube_pos_rel, cube_quat, cube_ang_vel, target_yaw, yaw_err, last_action.
- PPO: lr=1e-3 (adaptive KL, desired_kl=0.01), entropy_coef=0.005, hidden_dims=(512,256,128), init_std=0.5, log_std clamped [-4,1].

## Validation metrics (selection = reorient_score)

| metric | value |
|---|---|
| reorient_score | 0.347636 |
| orient_rmse | 0.227570 rad (~13.0°) |
| hold_err | 0.201666 rad |
| drop_rate | 0.087891 |
| success_rate | 0.759766 |
| settle_time | 0.118608 s |
| action_slew | 0.107253 (2.681 rad/s) |

## Behavior

Reorients toward target and reaches ~76% of goals, but drops the cube on ~8.8% of episodes, with a fairly high steady-state hold error and noticeable action chatter.
