# Best model — Orcahand joint tracking (`exp03`)

| | |
|---|---|
| **Iteration** | 12 |
| **Commit** | `0aa21d9` — cut HAND_KD to 0.02 |
| **Checkpoint** | `model_399.pt` (seed-A run of iteration 12) |
| **Training seed** | A = 3742 |
| **Evaluation** | `EVAL_SEED = 777`, `EVAL_NUM_ENVS = 1024` |

## Validation metrics (3-seed)

| | seed A (3742) | seed B (101) | seed C (202) | mean | s.e. |
|---|---|---|---|---|---|
| `val_track_score` | 0.112689 | 0.112816 | 0.113026 | **0.112844** | 0.000098 |

**Held-out test** (`test.py`, `TEST_SEED = 24601`, 2048 envs, reporting only):
`test_track_rmse = 0.088817`, `test_hold_rmse = 0.097385`, `test_settle_time = 0.014699 s`,
`test_success = 1.000000`.

3-seed means of the secondary metrics: `track_rmse = 0.090767`, `hold_rmse = 0.100139`,
`hold_vel_rmse = 1.471815`, `settle_time = 0.015304 s`, `success_rate = 1.000000`.

## Configuration

`model.py`
- `HAND_KP = 2.0`, **`HAND_KD = 0.02`**, `HAND_ACTION_SCALE = 1.0`
- Observations: `joint_pos`, `joint_vel`, `ref_pos`, `ref_vel`, `track_err`, `actions`
  (uniform noise ±0.01 on `joint_pos`, ±0.05 on `joint_vel`)
- Rewards: `track_pos` Gaussian **`std = 0.35`** at `+1.0`, `action_rate` at `-0.001`,
  **`track_reach` L1 at `-1.0`**, `track_vel` inactive at `0.0`

`train.py`: `lr = 1e-3` adaptive, **`gamma = 0.95`**, `lam = 0.95`,
`entropy_coef = 0.005`, **`desired_kl = 0.06`**, `clip_param = 0.2`, 5 epochs, 4 minibatches,
hidden dims `(512, 256, 128)` ELU, `init_std = 0.5`.

## Provenance

Final controller of experiment `exp03` (branch `orca_tracking_tuning/exp03`), selected after 18
iterations; the search halted on the five-consecutive-iterations-without-a-new-best rule.
Baseline `val_track_score` was `0.668291`, so this is an 83% reduction of the selection metric.
See `search_journal.md` for the reasoning behind each change.
