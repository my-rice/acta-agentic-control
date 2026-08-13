# Best Model — iteration 7 (delta action interface)

| Field | Value |
|---|---|
| Experiment | `exp04` (branch `orca_inhand_tuning/exp04`) |
| Iteration | 7 — `keep` |
| Commit | `e769ea6` |
| Checkpoint | seed-A run `logs/orcahand_inhand/2026-08-13_14-17-51/model_399.pt` |
| Video | `best_model/policy.mp4` (= `videos/iter_07_keep.mp4`) |
| Previous best | iteration 0 baseline, `reorient_score` 0.311938 ± 0.011874 |

## Configuration — changes relative to the baseline

Exactly one change, in `model.py`: **the action interface is delta / incremental**
instead of absolute.

Baseline (absolute): `target = grasp_pose + HAND_ACTION_SCALE * action`, so a zero action
snaps back to the grasp pose and each step's target is rebuilt from scratch.

Iteration 7 (`IntegratedJointPositionAction`):

```text
state  <- clip(state + DELTA_SCALE * action, -HAND_ACTION_SCALE, +HAND_ACTION_SCALE)
target  = grasp_pose + state
```

with `DELTA_SCALE = 0.1` rad per unit action per control step. A zero action now *holds* the
current target. `state` is clipped to ±`HAND_ACTION_SCALE`, so the effective joint-offset scale
is unchanged from the baseline (as the frozen-parameter list requires) — only the way the policy
reaches an offset changes. `state` resets to zero on episode reset, so every episode still starts
exactly at the grasp pose.

One observation term was added as part of that interface, not as a free choice: `cmd_offset`
(`action_offset_state`, 17 dims) exposes the integrator state. The commanded offset is now internal
state that the position servo does not track exactly under contact load, so without it the policy
cannot tell where its own integrator is. Actor observation dim 63 → 80.

Everything else is the iteration-0 baseline, unchanged:
- Rewards: `reorient` (Gaussian, w=1.0, std=0.25), `keep_held` (Gaussian, w=0.5, std=0.04),
  `action_rate` (L2, w=-0.05), `reorient_reach` (L1, w=0.0, inactive).
- Other observations: `joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`,
  `target_yaw`, `yaw_err`, `actions`, with the baseline noise levels.
- PPO: `learning_rate=1e-3` adaptive, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
  `desired_kl=0.01`, `clip_param=0.2`, 5 epochs, 4 minibatches, `max_grad_norm=1.0`,
  `value_loss_coef=1.0`.
- Network: `hidden_dims=(512, 256, 128)`, ELU, `obs_normalization=True`.
- Action distribution `ClampedLogStdGaussian`: `init_std=0.5`, `log_std_min=-4.0`, `log_std_max=1.0`.

Frozen throughout: `HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`, budget
`TRAIN_NUM_ENVS=2048 × NUM_STEPS_PER_ENV=32 × MAX_ITERATIONS=400`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

**`reorient_score` = 0.230362 ± 0.003963** (3-seed mean ± s.e.), against the previous best's
0.311938 ± 0.011874 — an improvement of 0.0816, about 6.9 incumbent standard errors.

| Seed | `reorient_score` | previous best |
|---|---|---|
| A = 3742 | 0.237525 | 0.292457 |
| B = 101 | 0.223840 | 0.333441 |
| C = 202 | 0.229722 | 0.309916 |

3-seed means, with the baseline for comparison:

| Metric | Iteration 7 | Baseline | Change |
|---|---|---|---|
| `orient_rmse` | 0.193632 rad | 0.214197 | −9.6% |
| `hold_err` | 0.135456 rad | 0.181423 | −25.3% |
| `drop_rate` | **0.016927** | 0.067383 | **−74.9%** |
| `success_rate` | 0.908854 | 0.805176 | +12.9% |
| `settle_time` | 0.141766 s | 0.112821 | +25.7% |
| `action_slew` | 0.066012 | 0.101194 | −34.8% |
| `test_orient_rmse` | not run | not run | — |

**Caveat on `action_slew`.** The scorer measures the mean per-step |Δ policy action|. Under the
baseline's absolute convention that is the change in the joint target; under the delta convention
the action *is* a rate, so this measures the change in commanded rate. The 0.066 figure is therefore
not physically comparable to the baseline's 0.101. The decision does not rest on it: holding
`action_slew` fixed at the baseline value, this configuration would still score 0.2409 against the
incumbent's 0.3119. The verdict is driven by `drop_rate` (−0.0505 of the −0.0816 total) and
`orient_rmse` (−0.0206), both of which are interface-independent measurements read off the simulator.

## Behavior

Holds the cube far more securely than the baseline: it drops on 1.7% of episodes against 6.7%, and
the fingers stay wrapped around the cube in a closed cupping posture throughout rather than splaying.
Reorientation accuracy improved alongside it — `hold_err` fell by a quarter to 0.135 rad (~7.8°) and
success rose to 91%. The one regression is speed: `settle_time` rose 26% to 0.142 s, which is the
expected price of rate-limiting the target (`DELTA_SCALE = 0.1` needs 5 control steps to traverse the
full offset range). The policy now turns the cube with a steady deliberate motion and parks on the
target, instead of the baseline's fast snap to a position a few degrees short.
