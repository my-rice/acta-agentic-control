# Best model — iteration 2 (two-scale reorientation kernel)

| field | value |
|---|---|
| iteration | 2 (`keep`) |
| commit | `e85af7d` |
| checkpoint | seed-A (`3742`) run `logs/orcahand_inhand/2026-08-28_09-56-24/model_399.pt` |

## Configuration (changes relative to baseline)

`model.py`, `reorient_reward` only. The single Gaussian `exp(-e^2/0.25^2)` is replaced by a
two-scale kernel with the same weight (1.0) and the same maximum (1.0 at zero error):

```python
0.5 * exp(-e^2 / 0.45^2) + 0.5 * exp(-e^2 / 0.10^2)
```

Everything else is the baseline: `keep_held` Gaussian (`std=0.04`) w=0.5,
`action_rate_l2` w=-0.05, `reorient_reach` w=0.0 (inactive), the baseline observation set,
and the baseline PPO setup (lr 1e-3 adaptive, gamma 0.99, lam 0.95, entropy 0.005,
desired_kl 0.01, 5 epochs, 4 minibatches, net (512, 256, 128) elu, `init_std` 0.5).

## Validation metrics (frozen eval set, `EVAL_SEED=777`, 1024 envs)

| metric | 3-seed mean | baseline (iter 0) |
|---|---|---|
| **`reorient_score`** | **0.291868 +/- 0.015758 (s.e.)** | 0.317347 +/- 0.006238 |
| per-seed score | A 0.283030 · B 0.270088 · C 0.322486 | A 0.308984 · B 0.313511 · C 0.329547 |
| `orient_rmse` | 0.207377 rad | 0.214490 |
| `hold_err` | 0.171063 rad | 0.181710 |
| `drop_rate` | 0.057943 | 0.073568 |
| `success_rate` | 0.837158 | 0.809082 |
| `settle_time` | 0.110828 s | 0.113159 |
| `action_slew` | 0.088493 (~2.21 rad/s) | 0.097632 |

Video: `best_model/policy.mp4` (seed-A checkpoint, replayed at `EVAL_SEED`).
