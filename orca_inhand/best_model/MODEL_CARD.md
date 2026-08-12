# Best Model — `exp03`

| Field | Value |
|---|---|
| Iteration | 5 (`keep`) |
| Commit | `c15bd53` |
| Branch | `orca_inhand_tuning/exp03` |
| Checkpoint | seed-A (3742) run, `model_399.pt` |
| Video | `best_model/policy.mp4` |
| Supersedes | iteration 0 (baseline), `0.311981 +/- 0.025353` |

## Configuration (changes relative to baseline)

Three changes in `model.py`, accumulated over iterations 2 and 5. `train.py` is untouched from baseline.

1. `reorient_reach` (L1 folded-yaw-error penalty): weight `0.0` (inactive) -> **`-2.0`**.
   Adds a constant-magnitude pull onto the target where the Gaussian kernel has flattened out.
2. `keep_held`: weight `0.5` -> **`1.5`**.
   Pays for the drops that the L1 pressure would otherwise cause.
3. `yaw_err` and `cube_ang_vel` observations: **`history_length=3`** (current + 2 past steps, flattened).
   Actor observation dim `63` -> `71`. Gives the policy the error dynamics it previously had to infer
   from a single frame.

Everything else is baseline: `reorient` Gaussian `weight=1.0, std=0.25`; `action_rate` L2 `weight=-0.05`;
`HAND_KP = 3.0`, `HAND_KD = 0.2`, `HAND_ACTION_SCALE = 0.5`; frozen hardware `effort_limit = 2.5`,
`armature = 0.005`, `frictionloss = 0.001`; `JointPositionActionCfg` over all 17 joints with
`use_default_offset=True`; observation terms `joint_pos` (+-0.01), `joint_vel` (+-0.05), `cube_pos` (+-0.002),
`cube_quat` (+-0.01), `cube_ang_vel` (+-0.05), `target_yaw`, `yaw_err`, `actions`;
`ClampedLogStdGaussian` with `init_std=0.5`, `log_std` in `[-4, 1]`.

**`train.py`** (`config_pars`, unchanged from baseline)

`learning_rate=1e-3`, `schedule=adaptive`, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
`desired_kl=0.01`, `clip_param=0.2`, `num_learning_epochs=5`, `num_mini_batches=4`,
`max_grad_norm=1.0`, `value_loss_coef=1.0`, `hidden_dims=(512,256,128)`, `activation=elu`,
`obs_normalization=True`.

## Validation metrics (1024 envs @ eval seed 777)

Selection metric `reorient_score` (minimize), 3-seed mean +/- s.e.:

**0.257361 +/- 0.004000**

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.265072 | 0.202792 | 0.164598 | 0.022461 | 0.823730 | 0.114575 | 0.132731 |
| B = 101  | 0.255350 | 0.194187 | 0.162602 | 0.020508 | 0.828369 | 0.110737 | 0.135516 |
| C = 202  | 0.251661 | 0.190161 | 0.146810 | 0.024414 | 0.857178 | 0.115361 | 0.123618 |
| **mean** | **0.257361** | 0.195713 | 0.158003 | 0.022461 | 0.836426 | 0.113558 | 0.130622 |

Improvement over the baseline: `-0.0546` on the selection metric (`-17.5%`), driven by a drop rate cut from
6.2% to 2.2% and `orient_rmse` from 0.2192 to 0.1957, against a smoothness cost (`action_slew` 0.1022 ->
0.1306) that is worth only `+0.009` at `SMOOTH_LAMBDA = 0.3`. Every one of the three seeds beats the
baseline's best seed.

## Held-out test (`test.py`, 2048 envs @ test seed 24601)

Run on this checkpoint (seed A) at the end of the experiment. Reporting only — never used for selection.

| metric | held-out test | this checkpoint's validation | delta |
|---|---|---|---|
| `reorient_score` | 0.269600 | 0.265072 | +0.0045 |
| `orient_rmse` | 0.204830 | 0.202792 | +0.0020 |
| `hold_err` | 0.169530 | 0.164598 | +0.0049 |
| `drop_rate` | 0.024414 | 0.022461 | +0.0020 |
| `success_rate` | 0.815674 | 0.823730 | -0.0081 |
| `settle_time` | 0.118540 | 0.114575 | +0.0040 |

The held-out numbers track the validation numbers to within about 1% on every metric, so the controller
generalizes across goal/cube samples rather than being fitted to the validation seed.

## Status

Final model of experiment `exp03`. Sixteen iterations were run; this configuration was the only `keep`.
Iterations 6-16 tested eleven further changes against it — observations, reward weights and shapes, strategy
constraints, exploration, learning rate, network capacity, PPO epochs, and the servo gains — and all were
discarded, several by explicit two-sided brackets (`keep_held` at 1.0 / 1.5 / 2.0; kernel `std` at
0.12 / 0.25 / 0.35). See `search_journal.md` for the reasoning and `results.tsv` for the full table.
