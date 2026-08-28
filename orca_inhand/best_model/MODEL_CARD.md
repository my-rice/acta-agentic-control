# Best model — iteration 0 (baseline)

| field | value |
|---|---|
| iteration | 0 (`baseline`) |
| commit | `e00ba38` |
| checkpoint | seed-A (`3742`) run `logs/orcahand_inhand/2026-08-28_09-02-28/model_399.pt` |
| config | `model.py` / `train.py` exactly as the branch starts — no change |

## Configuration (relative to baseline)

None: this *is* the baseline.

- rewards: `reorient` Gaussian (`std=0.25`) w=1.0, `keep_held` Gaussian (`std=0.04`) w=0.5,
  `action_rate_l2` w=-0.05, `reorient_reach` (L1) w=0.0 (inactive).
- observations: `joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`,
  `target_yaw`, `yaw_err`, `actions`.
- PPO: lr 1e-3 adaptive, gamma 0.99, lam 0.95, entropy 0.005, desired_kl 0.01,
  5 epochs, 4 minibatches, net (512, 256, 128) elu, `init_std` 0.5.

## Validation metrics (frozen eval set, `EVAL_SEED=777`, 1024 envs)

| metric | 3-seed mean |
|---|---|
| **`reorient_score`** | **0.317347 +/- 0.006238 (s.e.)** |
| per-seed score | A(3742) 0.308984 · B(101) 0.313511 · C(202) 0.329547 |
| `orient_rmse` | 0.214490 rad |
| `hold_err` | 0.181710 rad |
| `drop_rate` | 0.073568 |
| `success_rate` | 0.809082 |
| `settle_time` | 0.113159 s |
| `action_slew` | 0.097632 (~2.44 rad/s) |

Video: `best_model/policy.mp4` (seed-A checkpoint, replayed at `EVAL_SEED`).
