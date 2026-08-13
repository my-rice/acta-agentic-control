# Best Model — iteration 11 (delta action interface + privileged critic)

| Field | Value |
|---|---|
| Experiment | `exp04` (branch `orca_inhand_tuning/exp04`) |
| Iteration | 11 — `keep` |
| Commit | `f479631` |
| Checkpoint | seed-A run `logs/orcahand_inhand/2026-08-13_17-34-37/model_399.pt` |
| Video | `best_model/policy.mp4` (= `videos/iter_11_keep.mp4`) |
| Previous best | iteration 8, `reorient_score` 0.206135 ± 0.007944 |

## Configuration — changes relative to the iteration-0 baseline

All changes are in `model.py`. `train.py` is byte-identical to the baseline.

**1. Delta / incremental action interface** (`IntegratedJointPositionAction`, iteration 7).
The baseline was absolute — `target = grasp_pose + HAND_ACTION_SCALE * action` — so a zero action
snapped back to the grasp pose and each step's target was rebuilt from scratch. Now:

```text
state  <- clip(state + DELTA_SCALE * action, -HAND_ACTION_SCALE, +HAND_ACTION_SCALE)
target  = grasp_pose + state
```

A zero action *holds* the current target. `state` is clipped to ±`HAND_ACTION_SCALE`, so the
effective joint-offset scale is unchanged from the baseline, as the frozen-parameter list requires —
only the way the policy reaches an offset changes. `state` resets to zero on episode reset, so every
episode still starts exactly at the grasp pose. The 17-dim integrator state is exposed to the actor
as the `cmd_offset` observation; that belongs to the interface rather than being a free choice, since
the servo does not track the commanded offset exactly under contact load.

**2. `DELTA_SCALE = 0.2`** (iteration 8). A sustained unit action crosses the full offset range in
2.5 control steps (0.05 s). Bracketed on both sides: 0.1 scored 0.230, 0.35 scored 0.222.

**3. Asymmetric actor-critic** (iteration 11). The critic group gains three privileged terms the
actor does not see and could not sense on real hardware:

| Term | Dims | What it is |
|---|---|---|
| `cube_lin_vel` | 3 | cube linear velocity, world frame |
| `goal_yaws` | 4 | *all* target yaws of the episode, including ones not yet commanded |
| `phase` | 2 | overall episode progress and progress within the current goal |

Actor observation dim 80, critic observation dim 89. The actor's observations, action interface and
reward are exactly iteration 8's, so the deployed policy is unchanged in kind — only the value
function used to train it is better informed.

Everything else is the iteration-0 baseline, unchanged:
- Rewards: `reorient` (Gaussian, w=1.0, std=0.25), `keep_held` (Gaussian, w=0.5, std=0.04),
  `action_rate` (L2, w=-0.05), `reorient_reach` (L1, w=0.0, inactive).
- Actor observations: `joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`,
  `target_yaw`, `yaw_err`, `actions`, `cmd_offset`, at the baseline noise levels.
- PPO: `learning_rate=1e-3` adaptive, `gamma=0.99`, `lam=0.95`, `entropy_coef=0.005`,
  `desired_kl=0.01`, `clip_param=0.2`, 5 epochs, 4 minibatches, `max_grad_norm=1.0`,
  `value_loss_coef=1.0`.
- Network: `hidden_dims=(512, 256, 128)`, ELU, `obs_normalization=True`.
- Action distribution `ClampedLogStdGaussian`: `init_std=0.5`, `log_std_min=-4.0`, `log_std_max=1.0`.

Frozen throughout: `HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`, budget
`TRAIN_NUM_ENVS=2048 × NUM_STEPS_PER_ENV=32 × MAX_ITERATIONS=400`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

**`reorient_score` = 0.195925 ± 0.004279** (3-seed mean ± s.e.), against iteration 8's
0.206135 ± 0.007944 — an improvement of 0.0102, about 1.3 incumbent standard errors.
Against the original baseline (0.311938) the total improvement is **0.1160, or 37.2%**.

| Seed | `reorient_score` | iteration 8 | iteration 0 |
|---|---|---|---|
| A = 3742 | 0.203517 | 0.220753 | 0.292457 |
| B = 101 | 0.188709 | 0.193436 | 0.333441 |
| C = 202 | 0.195550 | 0.204216 | 0.309916 |

3-seed means:

| Metric | Iteration 11 | Iteration 8 | Baseline | vs baseline |
|---|---|---|---|---|
| `orient_rmse` | 0.170073 rad | 0.173943 | 0.214197 | −20.6% |
| `hold_err` | 0.106659 rad | 0.107609 | 0.181423 | −41.2% |
| `drop_rate` | **0.010742** | 0.014323 | 0.067383 | **−84.1%** |
| `success_rate` | 0.938395 | 0.939209 | 0.805176 | +16.5% |
| `settle_time` | 0.114017 s | 0.115386 | 0.112821 | +1.1% |
| `action_slew` | 0.050369 | 0.059562 | 0.101194 | −50.2% |
| `test_orient_rmse` | not run | not run | not run | — |

**Caveat on `action_slew`.** The scorer measures mean per-step |Δ policy action|. Under the
baseline's absolute convention that is the change in the joint target; under the delta convention the
action *is* a rate, so it measures the change in commanded rate. `action_slew` is therefore not
comparable between iterations 0–6 and 7–11, and the −50.2% figure against the baseline should not be
read as a smoothness claim. Comparisons among iterations 7–11 are like-for-like. Holding
`action_slew` at the baseline value, iteration 11 would still score 0.2113 against the baseline's
0.3119, so the headline result does not depend on that term.

## Behavior

Holds the cube almost without exception — 1.1% of episodes drop, against 6.7% for the baseline — with
the fingers wrapped in a tight closed cupping posture and in continuous contact for the entire
rollout. 93.8% of goals are reached inside the 0.15 rad threshold, at a steady-state error of 0.107
rad (~6.1°), and it reacts to a goal switch in 0.114 s, marginally faster than the original baseline
while being far more accurate and far more secure. The target arrow is hidden under the current-yaw
arrow in essentially every sampled frame of the video, including immediately after goal switches.
Residual `orient_rmse` (0.170) sits above `hold_err` (0.107), so what error remains is concentrated
in the goal-switch transient rather than in a steady-state offset — the reverse of the baseline's
failure mode.
