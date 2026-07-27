# All iterations — orca_inhand exp01

Composite selection metric **reorient_score** (lower is better) = `orient_rmse + drop_rate + 0.3·action_slew`. Δ columns are vs the baseline (iter 0). Only iter 3 was kept.

| # | Lever axis | Change | reorient_score | Δ score | orient_rmse | hold_err | drop_rate | success | action_slew | Decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:--|
| 0 | Baseline | baseline | 0.348 | — | 0.228 | 0.202 | 0.088 | 0.760 | 0.107 | keep (ref) |
| 1 | Reward shaping | L1 reach −4.0 | 0.377 | +0.029 | 0.224 | 0.202 | 0.113 | 0.753 | 0.131 | discard |
| 2 | Reward shaping | L1 reach −1.0 | 0.348 | +0.001 | 0.220 | 0.196 | 0.093 | 0.778 | 0.117 | discard |
| 3 | Reward shaping | action_rate −0.10 | 0.286 | -0.061 | 0.207 | 0.169 | 0.058 | 0.838 | 0.073 | **KEEP** ⭐ |
| 4 | Reward shaping | L1+smooth combo | 0.326 | -0.021 | 0.220 | 0.192 | 0.079 | 0.781 | 0.092 | discard |
| 5 | Reward shaping | action_rate −0.15 | 0.273 | -0.075 | 0.208 | 0.167 | 0.042 | 0.849 | 0.077 | discard |
| 6 | Reward shaping | kernel std 0.18 | 0.369 | +0.021 | 0.240 | 0.208 | 0.102 | 0.757 | 0.091 | discard |
| 7 | Reward shaping | keep_held 0.7 | 0.303 | -0.045 | 0.218 | 0.179 | 0.062 | 0.822 | 0.078 | discard |
| 8 | Exploration | entropy 0.002 | 0.374 | +0.027 | 0.237 | 0.206 | 0.113 | 0.753 | 0.081 | discard |
| 9 | Network size | bigger network | 0.306 | -0.042 | 0.213 | 0.179 | 0.070 | 0.815 | 0.077 | discard |
| 10 | Exploration | entropy 0.01 | 0.260 | -0.088 | 0.205 | 0.163 | 0.033 | 0.829 | 0.072 | discard |
| 11 | Observation | obs cube lin_vel | 0.326 | -0.021 | 0.222 | 0.192 | 0.080 | 0.786 | 0.082 | discard |
| 12 | Learning rate | desired_kl 0.006 | 0.338 | -0.009 | 0.239 | 0.211 | 0.081 | 0.724 | 0.060 | discard |
| 13 | Learning rate | desired_kl 0.015 | 0.344 | -0.003 | 0.229 | 0.199 | 0.088 | 0.775 | 0.090 | discard |
| 14 | Action init_std | init_std 0.8 | 0.364 | +0.016 | 0.239 | 0.211 | 0.101 | 0.756 | 0.081 | discard |
| 15 | Action init_std | init_std 0.3 | 0.390 | +0.043 | 0.247 | 0.223 | 0.120 | 0.716 | 0.077 | discard |

> **Note on iters 5 & 10.** Their *default-seed* scores (0.273, 0.260) beat iter 3's 0.286, but both were **discarded on the variance guard**: re-run at confirm seed 101 they scored 0.363 and 0.312 (vs iter 3's robust 0.260). The composite is only trusted when it holds across seeds — see `fig3_variance_guard.png`.
