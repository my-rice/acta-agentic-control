# Best model — Orcahand joint tracking (`exp03`)

| | |
|---|---|
| **Iteration** | 02 |
| **Commit** | `212b3a9` — gamma 0.99 -> 0.95 (shorter credit horizon) |
| **Checkpoint** | `model_399.pt` (seed-A run of iteration 02) |
| **Training seed** | A = 3742 |
| **Evaluation** | `EVAL_SEED = 777`, `EVAL_NUM_ENVS = 1024` |

## Validation metrics (3-seed)

| | seed A (3742) | seed B (101) | seed C (202) | mean | s.e. |
|---|---|---|---|---|---|
| `val_track_score` | 0.371079 | 0.357350 | 0.435625 | **0.388018** | 0.024131 |

3-seed means of the secondary metrics: `track_rmse = 0.367805`, `hold_rmse = 0.406153`,
`hold_vel_rmse = 1.347529`, `settle_time = 0.243762 s`, `success_rate = 0.380952`.

## Configuration

`model.py`
- `HAND_KP = 2.0`, `HAND_KD = 0.1`, `HAND_ACTION_SCALE = 1.0`
- Observations: `joint_pos`, `joint_vel`, `ref_pos`, `ref_vel`, `track_err`, `actions`
  (uniform noise ±0.01 on `joint_pos`, ±0.05 on `joint_vel`)
- Rewards: `track_pos` Gaussian `std = 0.15` at `+1.0`, `action_rate` at `-0.001`,
  **`track_reach` L1 at `-1.0`**, `track_vel` inactive at `0.0`

`train.py`: `lr = 1e-3` adaptive, **`gamma = 0.95`**, `lam = 0.95`,
`entropy_coef = 0.005`, `desired_kl = 0.01`, `clip_param = 0.2`, 5 epochs, 4 minibatches,
hidden dims `(512, 256, 128)` ELU, `init_std = 0.5`.
