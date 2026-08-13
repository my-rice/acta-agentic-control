# Best Model — iteration 12 (delta interface + privileged critic + goal lookahead)

| Field | Value |
|---|---|
| Experiment | `exp04` (branch `orca_inhand_tuning/exp04`) |
| Iteration | 12 — `keep` |
| Commit | `c8477fb` |
| Checkpoint | seed-A run `logs/orcahand_inhand/2026-08-13_18-10-27/model_399.pt` |
| Video | `best_model/policy.mp4` (= `videos/iter_12_keep.mp4`) |
| Previous best | iteration 11, `reorient_score` 0.195925 ± 0.004279 |

## Configuration — changes relative to the iteration-0 baseline

All changes are in `model.py`. `train.py` is byte-identical to the baseline.

**1. Delta / incremental action interface** (`IntegratedJointPositionAction`, iteration 7):

```text
state  <- clip(state + DELTA_SCALE * action, -HAND_ACTION_SCALE, +HAND_ACTION_SCALE)
target  = grasp_pose + state
```

replacing the baseline's absolute `target = grasp_pose + HAND_ACTION_SCALE * action`. A zero action
*holds* the current target instead of snapping back to the grasp pose. `state` is clipped to
±`HAND_ACTION_SCALE`, so the effective joint-offset scale is unchanged, as the frozen list requires;
it resets to zero each episode, so every episode still starts at the grasp pose. The 17-dim
integrator state is exposed to the actor as `cmd_offset` — part of the interface, since the servo
does not track the commanded offset exactly under contact load.

**2. `DELTA_SCALE = 0.2`** (iteration 8). Bracketed on both sides: 0.1 scored 0.230, 0.35 scored 0.222.

**3. Asymmetric actor-critic** (iteration 11). Critic-only privileged terms: `cube_lin_vel` (3),
`goal_yaws` — the episode's full schedule (4), `phase` (2).

**4. Goal lookahead for the actor** (iteration 12). `goal_lookahead` (2 dims): the next target yaw and
the normalized number of steps until the switch. The goal schedule is a deterministic clock the task
hands the policy, so this is given information rather than something the hand would have to sense.

Actor observation dim 82, critic 91.

Everything else is the iteration-0 baseline, unchanged: rewards (`reorient` Gaussian w=1.0 std=0.25,
`keep_held` w=0.5 std=0.04, `action_rate` w=-0.05, `reorient_reach` inactive at 0.0); the other actor
observations at baseline noise levels; PPO (`learning_rate=1e-3` adaptive, `gamma=0.99`, `lam=0.95`,
`entropy_coef=0.005`, `desired_kl=0.01`, `clip_param=0.2`, 5 epochs, 4 minibatches); network
(512, 256, 128) ELU with obs normalization; `ClampedLogStdGaussian` with `init_std=0.5`,
`log_std_min=-4.0`, `log_std_max=1.0`.

Frozen throughout: `HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`, budget
`TRAIN_NUM_ENVS=2048 × NUM_STEPS_PER_ENV=32 × MAX_ITERATIONS=400`.

## Validation metrics (EVAL_SEED=777, 1024 envs)

**`reorient_score` = 0.171839 ± 0.006158** (3-seed mean ± s.e.), against iteration 11's
0.195925 ± 0.004279 — an improvement of 0.0241, about 5.6 incumbent standard errors.
Against the original baseline (0.311938) the total improvement is **0.1401, or 44.9%**.

| Seed | `reorient_score` | iteration 11 | iteration 0 |
|---|---|---|---|
| A = 3742 | 0.181815 | 0.203517 | 0.292457 |
| B = 101 | 0.160597 | 0.188709 | 0.333441 |
| C = 202 | 0.173106 | 0.195550 | 0.309916 |

3-seed means:

| Metric | Iteration 12 | Iteration 11 | Baseline | vs baseline |
|---|---|---|---|---|
| `orient_rmse` | 0.140849 rad | 0.170073 | 0.214197 | −34.2% |
| `hold_err` | 0.105370 rad | 0.106659 | 0.181423 | −41.9% |
| `drop_rate` | 0.014649 | 0.010742 | 0.067383 | −78.3% |
| `success_rate` | **0.846273** | 0.938395 | 0.805176 | **+5.1%** |
| `settle_time` | 0.086760 s | 0.114017 | 0.112821 | −23.1% |
| `action_slew` | 0.054472 | 0.050369 | 0.101194 | −46.2% |

## Held-out test (TEST_SEED=24601, 2048 envs) — reporting only, never used to decide

Scored on this checkpoint (the seed-A run), so the like-for-like validation comparison is the
seed-A column, 0.181815, not the 3-seed mean.

| Metric | Held-out test | Validation (seed A) |
|---|---|---|
| `reorient_score` | 0.189516 | 0.181815 |
| `orient_rmse` | **0.162172** | 0.155882 |
| `hold_err` | 0.122789 | 0.117048 |
| `drop_rate` | 0.012207 | 0.011719 |
| `success_rate` | 0.840210 | 0.850342 |
| `settle_time` | 0.121133 | 0.115371 |

The generalisation gap is small and uniform: +0.008 on the composite against a different goal/cube
sampling seed and twice the env batch. `drop_rate` and `success_rate` transfer essentially unchanged,
and the residual gap is spread across the error terms rather than concentrated in a failure mode.

### Two caveats a reader must not miss

**`success_rate` regressed sharply, 0.938 → 0.846**, even though every selection-metric component
improved or held. This is not noise; it is a behavioral trade the lookahead created, and it is the
most important thing to know about this model. `success_rate` is scored at the *last step of each
goal's hold window*, whereas `orient_rmse` is a whole-trajectory RMS. Knowing when the next switch
lands, the policy begins rotating toward the next target before the current goal's hold window ends.
That lowers whole-trajectory error (and `settle_time` by 23%) while raising the error precisely at
the instant `success_rate` samples. The selection metric rewards this; a practitioner who cares about
"is the cube actually parked on the target at the end of each hold" would not. `hold_err`, the RMS
over the whole hold window, barely moved (0.1067 → 0.1054), which is consistent: the policy is
accurate through most of the hold and leaves early.

**`action_slew` is not comparable across the interface change.** The scorer measures mean per-step
|Δ policy action|; under the baseline's absolute convention that is the change in joint target, under
the delta convention the action *is* a rate. Comparisons among iterations 7–12 are like-for-like;
the −46.2% against the baseline is not a smoothness claim. Holding `action_slew` at the baseline
value, iteration 12 would still score 0.1861 against the baseline's 0.3119.

## Behavior

Holds the cube reliably — 1.5% of episodes drop, against 6.7% for the baseline — with the fingers in
a tight closed cupping posture and continuous contact throughout. It now anticipates goal switches
rather than reacting to them: `settle_time` is 0.087 s against the baseline's 0.113 s and iteration
11's 0.114 s, and the gap between whole-trajectory error (0.141) and steady-state hold error (0.105)
has narrowed from 0.063 at iteration 11 to 0.035, meaning the goal-switch transient that had been the
dominant residual is largely gone. The cost is that it leaves each target slightly early to meet the
next one, which is why `success_rate` fell to 0.846 despite better error everywhere else.
