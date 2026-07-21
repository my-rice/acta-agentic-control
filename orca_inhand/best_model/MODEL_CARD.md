# Best Model — orca_inhand test01

**Commit:** `8d820c1` (baseline, iteration 0)
**Checkpoint:** `best_model/model.pt` (from `model_399.pt`, default SEED=3742 run)
**Video:** `best_model/policy.mp4`

## Validation metrics (frozen eval set, EVAL_SEED=777, 1024 envs)

| metric | value |
|---|---|
| reorient_score (selection) | 0.230753 |
| orient_rmse | 0.195596 |
| hold_err | 0.166938 |
| drop_rate | 0.035156 |
| success_rate | 0.827393 |
| settle_time | 0.094521 |

## Config (relative to baseline)

Baseline, unchanged `model.py` and `train.py`.

- Rewards: reorient (Gaussian, std=0.25, w=1.0), keep_held (Gaussian, std=0.04, w=0.5),
  action_rate_l2 (w=-0.001), reorient_reach L1 (w=0.0, disabled).
- Observations: joint_pos/vel, cube_pos_rel, cube_quat, cube_ang_vel, target_yaw, yaw_err, last_action.
- PPO: lr=1e-3 adaptive, gamma=0.99, lam=0.95, entropy=0.005, kl=0.01, clip=0.2,
  5 epochs, 4 minibatches, net (512,256,128) elu, init_std=0.5, clamped log-std [-4,1].

## Behavior note

Reorients well: 82.7% of goals reached within 0.15 rad, drops only 3.5% of episodes,
settles fast (~0.09 s). Whole-trajectory RMS yaw error ~0.20 rad (~11 deg); steady-state
hold error ~0.17 rad, i.e. most residual error is at the holds rather than in transit.
