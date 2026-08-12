# Best Model — `exp03`

| Field | Value |
|---|---|
| Iteration | 0 (baseline) |
| Commit | `3e41b38` |
| Branch | `orca_inhand_tuning/exp03` |
| Checkpoint | seed-A (3742) run, `model_399.pt` |
| Video | `best_model/policy.mp4` |

## Configuration

Unmodified branch baseline — `model.py` and `train.py` exactly as `master` left them.

**`model.py`**

- Actuators: `HAND_KP = 3.0`, `HAND_KD = 0.2`, `HAND_ACTION_SCALE = 0.5` (defaults from `prepare.py`);
  frozen hardware `effort_limit = 2.5`, `armature = 0.005`, `frictionloss = 0.001`.
- Action: `JointPositionActionCfg` over all 17 hand joints, offsets added to the grasp pose.
- Observations (actor, with corruption; critic identical without): `joint_pos` (±0.01), `joint_vel` (±0.05),
  `cube_pos` (±0.002), `cube_quat` (±0.01), `cube_ang_vel` (±0.05), `target_yaw`, `yaw_err`, `actions`. 63-dim.
- Rewards: `reorient` Gaussian kernel `weight=1.0, std=0.25`; `keep_held` Gaussian `weight=0.5, std=0.04`;
  `action_rate` L2 `weight=-0.05`; `reorient_reach` L1 `weight=0.0` (inactive).
- Distribution: `ClampedLogStdGaussian`, `init_std=0.5`, `log_std ∈ [-4, 1]`.

**`train.py`** (`config_pars`)

`learning_rate=1e-3`, `schedule=adaptive`, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
`desired_kl=0.01`, `clip_param=0.2`, `num_learning_epochs=5`, `num_mini_batches=4`,
`max_grad_norm=1.0`, `value_loss_coef=1.0`, `hidden_dims=(512,256,128)`, `activation=elu`,
`obs_normalization=True`.

## Validation metrics (1024 envs @ eval seed 777)

Selection metric `reorient_score` (minimize), 3-seed mean ± s.e.:

**0.31198 ± 0.02535**

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.262172 | 0.200624 | 0.164841 | 0.030273 | 0.832520 | 0.106274 | 0.104247 |
| B = 101  | 0.328659 | 0.222829 | 0.197695 | 0.073242 | 0.776367 | 0.119160 | 0.108627 |
| C = 202  | 0.345111 | 0.234029 | 0.205465 | 0.083008 | 0.733887 | 0.138730 | 0.093580 |
| **mean** | **0.311981** | 0.219161 | 0.189334 | 0.062174 | 0.780925 | 0.121388 | 0.102151 |

Held-out test (`test.py`): not run.
