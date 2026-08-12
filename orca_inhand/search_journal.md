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

**Feedback / next.** The user chose the L1 lever: enable `reorient_reach` at `-2.0`, and explicitly asked to
leave the PD gains and the action scale alone for now. That became iteration 1.

---

### Iteration 1 — enable `reorient_reach` L1 at `-2.0` (`9d789c0`)

**What was changed.** One line in `model.py`: the `reorient_reach` reward term's weight went from `0.0`
(inactive) to `-2.0`. Nothing else moved — the `reorient` Gaussian kept `weight=1.0, std=0.25`, `keep_held`
kept `weight=0.5`, `action_rate` kept `-0.05`, and `HAND_KP` / `HAND_KD` / `HAND_ACTION_SCALE` stayed at their
`prepare.py` defaults, per the user's instruction. Keeping it to a single lever was deliberate: the baseline's
noise band is wide, and bundling a narrower Gaussian into the same run would have made an ambiguous result
uninterpretable.

**Why.** The baseline's error budget was dominated by a steady-state residual, not by slow reaching: it
settled in 0.12 s and then parked at a `hold_err` of ~0.19 rad (~11 deg). The Gaussian kernel
`exp(-e^2 / std^2)` has a gradient proportional to `e`, so it flattens exactly where the remaining error lives;
the last few degrees earn almost no reward and the `action_rate` penalty is enough to out-vote closing them.
An L1 term has constant-magnitude gradient at any distance, so the hypothesis was that it would keep pulling
the cube onto the target through that flat region and convert the residual offset into real convergence.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.313084 | 0.206867 | 0.182007 | 0.071289 | 0.806152 | 0.102285 | 0.116426 |
| B = 101  | 0.319569 | 0.206650 | 0.178895 | 0.078125 | 0.815918 | 0.104614 | 0.115978 |
| C = 202  | 0.344761 | 0.219483 | 0.196921 | 0.085938 | 0.779541 | 0.110771 | 0.131133 |

**Mean = 0.325805, s.e. = 0.009661**, against the incumbent's `0.311981 +/- 0.025353`. The gap is `+0.0138`,
well inside `sem_best = 0.0254`, so this is a **tie** and the baseline stands.

The mechanism did roughly what it was supposed to, and it just did not pay. The L1 term bought exactly what
was predicted on the error side: `hold_err` improved from 0.1893 to 0.1859, `orient_rmse` from 0.2192 to
0.2110, `success` from 0.781 to 0.801, and `settle_time` from 0.121 s to 0.106 s — every orientation number
moved the right way, and consistently across all three seeds. But it paid for that with the other two
components. `action_slew` rose from 0.1022 to 0.1212 (the constant gradient keeps commanding corrections even
when the error is tiny, so the fingers never stop fidgeting), and `drop_rate` rose from 0.0622 to 0.0785 (the
extra pushing near the target shakes the cube loose more often). In the composite, `-0.008` of orientation
gain was cancelled by `+0.016` of drop and `+0.006` of smoothness. The reward pressure is real but it is
currently being spent on chatter rather than on accuracy.

One genuinely useful side effect: the seed spread collapsed. The s.e. fell from 0.0254 to 0.0097, and the
three seeds now sit within 0.032 of each other instead of 0.083. The L1 term makes training much more
reproducible even though it does not make it better, which supports the earlier reading that the baseline's
variance was mostly variance in how often each seed learned to drop.

**What the video shows.** `videos/iter_01_tie.mp4`. Side by side with the baseline the strategy is the same —
thumb and wrist pin the cube, fingers walk the yaw over in increments — but the fingers are visibly busier and
more splayed, working almost continuously instead of settling once the cube is near the target. That is the
`action_slew` increase made visible. The cube is held for the whole rendered episode; the extra drops show up
only in the batch statistics, not on camera.

**Status.** `tie` — the difference is below the seed noise, so this protocol cannot resolve it and the
incumbent baseline remains the best model. `best_model/` is unchanged. Per Section 9 the branch is reset back
to the baseline reward before the next candidate is built.

**Feedback / next.** Awaiting the user's feedback.
