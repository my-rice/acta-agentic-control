# Best Model — iteration 0 (baseline)

| Field | Value |
|---|---|
| Experiment | `exp04` (branch `orca_inhand_tuning/exp04`) |
| Iteration | 0 — baseline |
| Commit | `d0362b7` (branch start; `model.py` / `train.py` unmodified) |
| Checkpoint | seed-A run `logs/orcahand_inhand/2026-08-13_10-28-54/model_399.pt` |
| Video | `best_model/policy.mp4` (= `videos/iter_00_baseline.mp4`) |

## Configuration

Unmodified baseline — no changes relative to the branch start.

`model.py`
- Observations (actor + critic, identical): `joint_pos` (U-noise ±0.01), `joint_vel` (±0.05),
  `cube_pos` (±0.002), `cube_quat` (±0.01), `cube_ang_vel` (±0.05), `target_yaw`, `yaw_err`,
  `actions`. Actor observation corruption on, critic off. Actor obs dim 63.
- Rewards: `reorient` Gaussian on folded yaw error, `weight=1.0`, `std=0.25`;
  `keep_held` Gaussian on cube slip from rest, `weight=0.5`, `std=0.04`;
  `action_rate` L2, `weight=-0.05`; `reorient_reach` (L1 yaw error) `weight=0.0` (inactive).
- Action distribution `ClampedLogStdGaussian`: `init_std=0.5`, `log_std_min=-4.0`, `log_std_max=1.0`.

`train.py` (`config_pars`)
- PPO: `learning_rate=1e-3`, `schedule=adaptive`, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
  `desired_kl=0.01`, `clip_param=0.2`, `num_learning_epochs=5`, `num_mini_batches=4`,
  `max_grad_norm=1.0`, `value_loss_coef=1.0`.
- Network: `hidden_dims=(512, 256, 128)`, `activation=elu`, `obs_normalization=True`.

Frozen throughout: `HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`,
budget `TRAIN_NUM_ENVS=2048 × NUM_STEPS_PER_ENV=32 × MAX_ITERATIONS=400`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

**`reorient_score` = 0.311938 ± 0.011874** (3-seed mean ± s.e.)

| Seed | `reorient_score` |
|---|---|
| A = 3742 | 0.292457 |
| B = 101 | 0.333441 |
| C = 202 | 0.309916 |

3-seed means of the components and the report-only metrics:

| Metric | Value |
|---|---|
| `orient_rmse` | 0.214197 rad |
| `hold_err` | 0.181423 rad |
| `drop_rate` | 0.067383 |
| `success_rate` | 0.805176 |
| `settle_time` | 0.112821 s |
| `action_slew` | 0.101194 (≈ 2.53 rad/s) |
| `test_orient_rmse` | not run |

## Behavior

Cradles the cube reliably (drops on ~7% of episodes) and reacts to a goal switch almost
immediately (`settle_time` ≈ 0.11 s), reaching ~81% of goals inside the 0.15 rad threshold.
The residual error is a steady-state offset rather than a failure to move: `hold_err` (0.181 rad,
≈ 10.4°) is close to the whole-trajectory `orient_rmse` (0.214 rad), so the policy parks the cube
near — not on — the target and holds it there. The fingers keep a constant low-amplitude tremor
against the cube (`action_slew` ≈ 2.5 rad/s), which contributes 0.030 of the 0.312 score.
