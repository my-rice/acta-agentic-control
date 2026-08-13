# Best Model — iteration 8 (delta action interface, DELTA_SCALE 0.2)

| Field | Value |
|---|---|
| Experiment | `exp04` (branch `orca_inhand_tuning/exp04`) |
| Iteration | 8 — `keep` |
| Commit | `1e3aaaf` |
| Checkpoint | seed-A run `logs/orcahand_inhand/2026-08-13_14-50-28/model_399.pt` |
| Video | `best_model/policy.mp4` (= `videos/iter_08_keep.mp4`) |
| Previous best | iteration 7, `reorient_score` 0.230362 ± 0.003963 |

## Configuration — changes relative to the iteration-0 baseline

Two changes, both in `model.py`, both concerning the action interface.

**1. Delta / incremental action interface** (`IntegratedJointPositionAction`, added in iteration 7).
The baseline was absolute — `target = grasp_pose + HAND_ACTION_SCALE * action` — so a zero action
snapped back to the grasp pose and each step's target was rebuilt from scratch. Now:

```text
state  <- clip(state + DELTA_SCALE * action, -HAND_ACTION_SCALE, +HAND_ACTION_SCALE)
target  = grasp_pose + state
```

A zero action *holds* the current target. `state` is clipped to ±`HAND_ACTION_SCALE`, so the
effective joint-offset scale is unchanged from the baseline, as the frozen-parameter list requires —
only the way the policy reaches an offset changes. `state` resets to zero on episode reset, so every
episode still starts exactly at the grasp pose.

**2. `DELTA_SCALE = 0.2`** (iteration 8; was 0.1). A sustained unit action now traverses the full
offset range in 2.5 control steps (0.05 s) instead of 5 (0.10 s).

One observation term belongs to that interface rather than being a free choice: `cmd_offset`
(`action_offset_state`, 17 dims) exposes the integrator state, which the position servo does not
track exactly under contact load. Actor observation dim 63 → 80.

Everything else is the iteration-0 baseline, unchanged:
- Rewards: `reorient` (Gaussian, w=1.0, std=0.25), `keep_held` (Gaussian, w=0.5, std=0.04),
  `action_rate` (L2, w=-0.05), `reorient_reach` (L1, w=0.0, inactive).
- Other observations: `joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`,
  `target_yaw`, `yaw_err`, `actions`, at the baseline noise levels.
- PPO: `learning_rate=1e-3` adaptive, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
  `desired_kl=0.01`, `clip_param=0.2`, 5 epochs, 4 minibatches, `max_grad_norm=1.0`,
  `value_loss_coef=1.0`.
- Network: `hidden_dims=(512, 256, 128)`, ELU, `obs_normalization=True`.
- Action distribution `ClampedLogStdGaussian`: `init_std=0.5`, `log_std_min=-4.0`, `log_std_max=1.0`.

Frozen throughout: `HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`, budget
`TRAIN_NUM_ENVS=2048 × NUM_STEPS_PER_ENV=32 × MAX_ITERATIONS=400`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

**`reorient_score` = 0.206135 ± 0.007944** (3-seed mean ± s.e.), against iteration 7's
0.230362 ± 0.003963 — an improvement of 0.0242, about 6.1 incumbent standard errors.
Against the original baseline (0.311938) the total improvement is **0.1058, or 33.9%**.

| Seed | `reorient_score` | iteration 7 | iteration 0 |
|---|---|---|---|
| A = 3742 | 0.220753 | 0.237525 | 0.292457 |
| B = 101 | 0.193436 | 0.223840 | 0.333441 |
| C = 202 | 0.204216 | 0.229722 | 0.309916 |

3-seed means:

| Metric | Iteration 8 | Iteration 7 | Baseline | vs baseline |
|---|---|---|---|---|
| `orient_rmse` | 0.173943 rad | 0.193632 | 0.214197 | −18.8% |
| `hold_err` | 0.107609 rad | 0.135456 | 0.181423 | −40.7% |
| `drop_rate` | **0.014323** | 0.016927 | 0.067383 | **−78.7%** |
| `success_rate` | 0.939209 | 0.908854 | 0.805176 | +16.6% |
| `settle_time` | 0.115386 s | 0.141766 | 0.112821 | +2.3% |
| `action_slew` | 0.059562 | 0.066012 | 0.101194 | −41.1% |
| `test_orient_rmse` | not run | not run | not run | — |

**Caveat on `action_slew`.** The scorer measures the mean per-step |Δ policy action|. Under the
baseline's absolute convention that is the change in the joint target; under the delta convention the
action *is* a rate, so it measures the change in commanded rate. The 0.0596 figure is therefore not
physically comparable to the baseline's 0.1012, and comparisons of `action_slew` between iterations
0–6 and iterations 7–8 should not be read as a smoothness comparison. Iteration 8 vs iteration 7 *is*
a valid comparison (same interface). Holding `action_slew` at the baseline value, iteration 8 would
still score 0.2186 against the baseline's 0.3119, so the result does not depend on that term.

## Behavior

Holds the cube almost without fail — 1.4% of episodes drop, against 6.7% for the baseline — with the
fingers wrapped in a closed cupping posture and in continuous contact for the whole rollout. Accuracy
improved substantially with it: `hold_err` is down 41% to 0.108 rad (~6.2°) and 94% of goals are
reached inside the threshold. Iteration 7's one regression is gone: `settle_time` is back to 0.115 s,
within 2% of the baseline's 0.113 s, so the policy is now as quick off a goal switch as the original
while being far more accurate and far more secure. The residual `orient_rmse` (0.174) is now well
above `hold_err` (0.108), meaning what error remains is concentrated in the goal-switch transient
rather than in steady-state offset — the reverse of the baseline's problem.
