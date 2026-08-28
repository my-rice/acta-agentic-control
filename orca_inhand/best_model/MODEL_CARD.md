# Best model — iteration 5 (two-scale kernel + doubled PPO minibatches)

| field | value |
|---|---|
| iteration | 5 (`keep`) |
| commit | `a4d41c7` |
| checkpoint | seed-A (`3742`) run `logs/orcahand_inhand/2026-08-28_11-11-10/model_399.pt` |

## Configuration (changes relative to baseline)

`model.py` — the two-scale reorientation kernel from iteration 2:

```python
reorient = 0.5 * exp(-e^2 / 0.45^2) + 0.5 * exp(-e^2 / 0.10^2)   # weight 1.0
```

`train.py` — `num_mini_batches` **4 -> 8** (40 gradient updates per collection).

Everything else is the baseline: `keep_held` Gaussian (`std=0.04`) w=0.5, `action_rate_l2`
w=-0.05, `reorient_reach` w=0.0, the baseline observation set (no history), lr 1e-3
adaptive, gamma 0.99, lam 0.95, entropy 0.005, desired_kl 0.01, 5 epochs, net
(512, 256, 128) elu, `init_std` 0.5.

## Validation metrics (frozen eval set, `EVAL_SEED=777`, 1024 envs)

| metric | 3-seed mean | iter 2 | baseline |
|---|---|---|---|
| **`reorient_score`** | **0.275092 +/- 0.021019** | 0.291868 | 0.317347 |
| per-seed score | A 0.238996 · B 0.274481 · C 0.311800 | | |
| `orient_rmse` | 0.193693 rad | 0.207377 | 0.214490 |
| `hold_err` | 0.154236 rad | 0.171063 | 0.181710 |
| `drop_rate` | 0.056315 | 0.057943 | 0.073568 |
| `success_rate` | 0.859457 | 0.837158 | 0.809082 |
| `settle_time` | 0.101882 s | 0.110828 | 0.113159 |
| `action_slew` | 0.083613 (~2.09 rad/s) | 0.088493 | 0.097632 |

Video: `best_model/policy.mp4` (seed-A checkpoint, replayed at `EVAL_SEED`).
