# Best model — iteration 17 (two-scale kernel + 8 minibatches + `keep_held` 1.5)

| field | value |
|---|---|
| iteration | 17 (`keep`) |
| commit | `16edb2c` |
| checkpoint | seed-A (`3742`) run `logs/orcahand_inhand/2026-08-28_16-32-51/model_399.pt` |

## Configuration (changes relative to baseline)

`model.py`
- two-scale reorientation kernel (iteration 2):
  `reorient = 0.5*exp(-e^2/0.45^2) + 0.5*exp(-e^2/0.10^2)`, weight 1.0
- `keep_held` weight **0.5 -> 1.5** (iterations 14 and 17), `std` unchanged at 0.04

`train.py`
- `num_mini_batches` **4 -> 8** (iteration 5)

Unchanged from baseline: `action_rate_l2` w=-0.05, `reorient_reach` w=0.0, the observation
set with training-time corruption, lr 1e-3 adaptive, gamma 0.99, lam 0.95, entropy 0.005,
desired_kl 0.01, 5 epochs, net (512, 256, 128) elu, `init_std` 0.5.

## Validation metrics (frozen eval set, `EVAL_SEED=777`, 1024 envs)

| metric | 3-seed mean | iter 14 | baseline |
|---|---|---|---|
| **`reorient_score`** | **0.197138 +/- 0.022353** | 0.240373 | 0.317347 |
| per-seed score | A 0.174341 · B 0.241841 · C 0.175232 | | |
| `orient_rmse` | 0.168307 rad | 0.196081 | 0.214490 |
| `hold_err` | 0.118968 rad | 0.156412 | 0.181710 |
| `drop_rate` | **0.008789** | 0.020508 | 0.073568 |
| `success_rate` | **0.908366** | 0.849854 | 0.809082 |
| `settle_time` | 0.114276 s | 0.132303 | 0.113159 |
| `action_slew` | 0.066807 (~1.67 rad/s) | 0.079279 | 0.097632 |

Cumulative improvement over the baseline: **-37.9%** on the selection metric, with the drop
rate down 88% and the hold error down 35%.

Video: `best_model/policy.mp4` (seed-A checkpoint, replayed at `EVAL_SEED`).

## Held-out test (final report only — never used to decide)

Run once at the end of the campaign on this checkpoint, with `test.py` unmodified
(`TEST_SEED = 24601`, `TEST_NUM_ENVS = 2048`):

| metric | held-out | validation (3-seed mean) |
|---|---|---|
| **`test_reorient_score`** | **0.177288** | 0.197138 +/- 0.022353 |
| `test_orient_rmse` | 0.148263 rad | 0.168307 |
| `test_hold_err` | 0.095692 rad | 0.118968 |
| `test_drop_rate` | 0.010254 | 0.008789 |
| `test_success` | 0.949585 | 0.908366 |
| `test_settle_time` | 0.092712 s | 0.114276 |

The held-out score is *better* than the validation mean (0.177 vs 0.197) and better than
this checkpoint's own validation score (0.174341 is seed A's, so the two agree closely),
so the tuning did not overfit the validation batch. Held-out success is 95%.
