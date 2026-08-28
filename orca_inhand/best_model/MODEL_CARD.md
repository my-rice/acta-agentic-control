# Best model — iteration 14 (two-scale kernel + 8 minibatches + stronger `keep_held`)

| field | value |
|---|---|
| iteration | 14 (`keep`) |
| commit | `f1dc186` |
| checkpoint | seed-A (`3742`) run `logs/orcahand_inhand/2026-08-28_15-09-40/model_399.pt` |

## Configuration (changes relative to baseline)

`model.py`
- two-scale reorientation kernel (iteration 2):
  `reorient = 0.5*exp(-e^2/0.45^2) + 0.5*exp(-e^2/0.10^2)`, weight 1.0
- `keep_held` weight **0.5 -> 1.0** (iteration 14), `std` unchanged at 0.04

`train.py`
- `num_mini_batches` **4 -> 8** (iteration 5)

Unchanged from baseline: `action_rate_l2` w=-0.05, `reorient_reach` w=0.0, the observation
set (no history), lr 1e-3 adaptive, gamma 0.99, lam 0.95, entropy 0.005, desired_kl 0.01,
5 epochs, net (512, 256, 128) elu, `init_std` 0.5.

## Validation metrics (frozen eval set, `EVAL_SEED=777`, 1024 envs)

| metric | 3-seed mean | iter 5 | baseline |
|---|---|---|---|
| **`reorient_score`** | **0.240373 +/- 0.021843** | 0.275092 | 0.317347 |
| per-seed score | A 0.202826 · B 0.278487 · C 0.239806 | | |
| `orient_rmse` | 0.196081 rad | 0.193693 | 0.214490 |
| `hold_err` | 0.156412 rad | 0.154236 | 0.181710 |
| `drop_rate` | **0.020508** | 0.056315 | 0.073568 |
| `success_rate` | 0.849854 | 0.859457 | 0.809082 |
| `settle_time` | 0.132303 s | 0.101882 | 0.113159 |
| `action_slew` | 0.079279 (~1.98 rad/s) | 0.083613 | 0.097632 |

Seed A's 0.202826 is the best single run of the campaign. Cumulative improvement over the
baseline: **-24.3%** on the selection metric.

Video: `best_model/policy.mp4` (seed-A checkpoint, replayed at `EVAL_SEED`).
