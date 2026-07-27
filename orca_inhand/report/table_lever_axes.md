# The six lever axes explored

| Lever axis | Iterations | Parameters swept | Verdict |
|---|---|---|---|
| Reward shaping | 1, 2, 3, 4, 5, 6, 7 | L1 reach (−4/−1), action_rate (−0.10/−0.15), reorient kernel std (0.18), keep_held (0.7) | **Only robust win: action_rate −0.10 (iter 3)** |
| Exploration (entropy_coef) | 8, 10 | 0.002, 0.01 | Bracketed — 0.005 is the sweet spot |
| Network size | 9 | hidden_dims (512,512,256) | No gain under fixed budget |
| Observation | 11 | add cube_lin_vel (slip cue) | Did not reduce drops |
| Learning rate (desired_kl) | 12, 13 | 0.006, 0.015 | Bracketed — 0.01 is the sweet spot |
| Action init_std | 14, 15 | 0.8, 0.3 | Bracketed — 0.5 is the sweet spot |
