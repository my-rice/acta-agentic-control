# Search Journal — Orcahand In-Hand Reorientation

**Run tag:** `exp03` — branch `orca_inhand_tuning/exp03`, created from `master` at commit `6baecd4`.

**Seeds** (read from `prepare.py`, fixed for this experiment):

| Label | Value | Source |
|---|---|---|
| seed A | `3742` | `prepare.SEED` |
| seed B | `101` | `prepare.CONFIRM_SEEDS[0]` |
| seed C | `202` | `prepare.CONFIRM_SEEDS[1]` |

The `results.tsv` columns `score_seedA/B/C` refer to these values, in this order.

**Selection metric** (minimize): `val_reorient_score = val_orient_rmse + 1.0 * val_drop_rate + 0.3 * val_action_slew`,
evaluated on the validation batch (1024 envs at eval seed 777), averaged over the three training seeds.
Decision rule: keep if `mean_cand < mean_best - sem_best`, discard if `mean_cand > mean_best + sem_best`, otherwise tie (incumbent stands).

**Compute budget** (frozen): 2048 train envs x 32 steps/env x 400 iterations per run.

---

## Iterations

### Iteration 0 — baseline (reference)

**What was changed.** Nothing. Iteration 0 is by protocol the untouched branch state: `model.py` with the
`reorient` Gaussian kernel (`weight=1.0`, `std=0.25`), `keep_held` (`weight=0.5`, `std=0.04`), `action_rate`
(`weight=-0.05`) and the inactive `reorient_reach` L1 (`weight=0.0`); the 8-term observation set
(`joint_pos`, `joint_vel`, `cube_pos`, `cube_quat`, `cube_ang_vel`, `target_yaw`, `yaw_err`, `actions`, 63-dim);
`HAND_KP=3.0`, `HAND_KD=0.2`, `HAND_ACTION_SCALE=0.5`; and `train.py` with `lr=1e-3` on the adaptive KL
schedule, `entropy_coef=0.005`, 5 epochs / 4 minibatches, MLP `(512, 256, 128)` with ELU.

**Why.** This run exists only to fix the reference every later candidate is measured against, and to establish
the seed-to-seed noise floor (`sem`) that the keep/tie/discard rule needs.

**What happened.** All three runs completed without crashing.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.262172 | 0.200624 | 0.164841 | 0.030273 | 0.832520 | 0.106274 | 0.104247 |
| B = 101  | 0.328659 | 0.222829 | 0.197695 | 0.073242 | 0.776367 | 0.119160 | 0.108627 |
| C = 202  | 0.345111 | 0.234029 | 0.205465 | 0.083008 | 0.733887 | 0.138730 | 0.093580 |

**Mean = 0.311981, s.e. = 0.025353.**

The spread is large: seed A is 0.083 better than seed C, and essentially all of that gap comes from the drop
rate (3.0% vs 8.3%) with the orientation error following it (0.201 vs 0.234 rad). Two things follow. First,
the noise band is wide — a candidate has to beat 0.2865 to count as a `keep`, i.e. it needs to take about
8% off the score, so small nudges will be unresolvable. Second, dropping is what varies between seeds, which
makes the anti-drop side of the reward the natural first lever: whatever makes the drop rate reliably low
should also shrink the seed spread.

Decomposing the mean score: `orient_rmse` contributes 0.219, the drop term 0.062, and the smoothness term
`0.3 x 0.102 = 0.031`. Orientation error dominates, but 6.2% dropping is not a rounding error either.

**What the video shows.** `videos/iter_00_baseline.mp4`. The cube stays cradled in the palm for the whole
rollout in the rendered episode — nothing is dropped on camera. The hand does not really *rotate* the cube so
much as nudge it: the fingers make small, repeated flicking contacts against the near face while the wrist and
thumb hold the cube pinned, and the yaw creeps toward the target in small increments rather than in one clean
turn. The current-yaw and target-yaw arrows sit on top of each other for most of the rollout, with brief
visible separation just after a goal switch, which matches the low `settle_time` (0.12 s) and the residual
`hold_err` of 0.19 rad (~11 deg): it gets close quickly and then stops improving, sitting at a steady offset
instead of converging onto the target. That residual steady-state offset — not slow reaching — is where the
error budget goes.

**Status.** `baseline`. It is the current best by definition, so its seed-A checkpoint, card and video are in
`best_model/`.

**Feedback / next.** Awaiting the user's feedback.
