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
to the baseline reward before the next candidate is built (`81b37f0`).

**Feedback / next.** The user chose to keep the L1 term at `-2.0` and raise `keep_held` to `1.5`, i.e. pay for
the drop regression rather than back off the L1 pressure. That became iteration 2.

---

### Iteration 2 — L1 `-2.0` + `keep_held` raised to `1.5` (`f53a71a`)

**What was changed.** Two coupled edits in `model.py`, both in the reward dict: `reorient_reach` re-enabled at
`-2.0` (as in iteration 1) and `keep_held` raised from `0.5` to `1.5`. Gains and action scale untouched.

**Why.** Iteration 1 showed the L1 term buys real orientation accuracy but pays for it in drops and chatter.
Rather than weaken the L1 pressure, this strengthens the term that is supposed to resist it: if the drop
regression is the price of pushing harder near the target, a heavier `keep_held` should absorb it and let the
orientation gain survive into the composite.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.280910 | 0.205343 | 0.174271 | 0.038086 | 0.815186 | 0.116782 | 0.124939 |
| B = 101  | 0.283959 | 0.202270 | 0.171798 | 0.044922 | 0.827393 | 0.113013 | 0.122555 |
| C = 202  | 0.302923 | 0.212254 | 0.184189 | 0.051758 | 0.794434 | 0.115220 | 0.129705 |

**Mean = 0.289264, s.e. = 0.006886**, against the incumbent's `0.311981 +/- 0.025353`.

The hypothesis was confirmed on every sub-metric. The heavier `keep_held` did exactly what it was asked to do:
`drop_rate` fell from iteration 1's 0.0785 to 0.0449, below even the baseline's 0.0622 — so the anti-drop term
paid off the L1's cost and then some. Meanwhile the orientation gain from the L1 term survived intact:
`orient_rmse` 0.2066 (baseline 0.2192), `hold_err` 0.1768 (baseline 0.1893), `success` 0.812 (baseline 0.781).
Every single seed beat the baseline mean, and the worst seed here (0.3029) is better than two of the three
baseline seeds. The variance stayed tight, s.e. 0.0069, the smallest of the three iterations so far.

And it is still a **tie**. The gap to the incumbent is `-0.0227`, and `sem_best` is `0.0254`, so the candidate
needed to reach `0.286628` and landed at `0.289264` — it missed the keep threshold by `0.0026`, about a tenth
of the noise band. This is the case Section 1 warns about, and the rule is unambiguous: below the incumbent's
seed noise, the protocol cannot resolve it, so it is recorded as a tie and the baseline stands.

It is worth being precise about *why* this is frustrating, because it affects what to do next. The noise band
blocking the candidate is the **baseline's** noise (`sem_best = 0.0254`), which is inflated by the baseline's
own instability — its seeds ranged over 0.083, mostly because seed C learned to drop three times as often as
seed A. The candidate family is far more reproducible (spread 0.022, s.e. 0.0069). So the comparison is being
adjudicated by the incumbent's bad luck, not by the candidate's quality. The protocol is right to refuse to
call this a win on the evidence available; what it means practically is that the next change has to be large
enough to clear a 0.0254 band, not another refinement of the same size.

The remaining error budget also says where to push. Of the mean 0.2893: orientation 0.2066, drops 0.0449,
smoothness `0.3 x 0.1257 = 0.0377`. Smoothness is now the *worst-regressed* component relative to baseline
(0.1257 vs 0.1022, costing +0.007) and it is the one component no iteration has yet tried to fix.

**What the video shows.** `videos/iter_02_tie.mp4`. Clearly better containment than either previous iteration:
the cube sits deeper and higher in the palm, with the index and middle fingers curled around its near face
instead of just brushing it, and the thumb keeping it pinned against the palm. That is the heavier `keep_held`
made visible, and it matches the halved drop rate. The turning itself looks more committed — the cube visibly
changes face angle between goals rather than creeping. What has not improved is the fidgeting: the fingers are
still working continuously, including during the hold windows when the cube is already on target, which is
exactly the `action_slew` of 0.126 that is eating the gain.

**Status.** `tie` — the incumbent baseline stands and `best_model/` is unchanged, despite the candidate being
better on all six sub-metrics. Reset to the best kept commit before the next candidate (`574338a`).

**Feedback / next.** The user chose to pair the two smoothness levers: `action_rate` to `-0.20` and
`init_std` to `0.3`. That became iteration 3.

---

### Iteration 3 — smoothness push: `action_rate -0.20` + `init_std 0.3` (`030c617`)

**What was changed.** Built on iteration 2's reward (L1 `reorient_reach = -2.0`, `keep_held = 1.5`), then two
edits: `action_rate` weight from `-0.05` to `-0.20` in `model.py`, and `init_std` from `0.5` to `0.3` in
`train.py`'s `config_pars`.

A protocol note, recorded so the history is honest: Section 1 says not to build further work on a `tie`
candidate, and this iteration does exactly that by stacking on iteration 2's reward. It was run this way on
the user's explicit instruction. The reasoning offered at the time was that iteration 2's tie was a failure to
*resolve* a difference rather than evidence against the candidate — it beat the baseline on all six
sub-metrics — and that the decision here is still made against the baseline incumbent, so the decision rule
itself is not compromised. The risk being accepted is that a chain built on unresolved ground can drift away
from the incumbent without any single step being caught.

**Why.** After iteration 2, smoothness was the only component still worse than baseline: `action_slew` 0.1257
against the baseline's 0.1022, costing `+0.007` in the composite, and the video showed exactly where it came
from — fingers working continuously through the hold windows when the cube was already on target. A 4x heavier
action-rate penalty attacks that directly, and the lower `init_std` reduces the exploration noise injected into
the actions, which usually shows up as slew too.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.336279 | 0.232234 | 0.204076 | 0.081055 | 0.744873 | 0.145562 | 0.076634 |
| B = 101  | 0.342949 | 0.237717 | 0.211648 | 0.083008 | 0.748779 | 0.148823 | 0.074081 |
| C = 202  | 0.366341 | 0.251516 | 0.226364 | 0.092773 | 0.718750 | 0.165137 | 0.073507 |

**Mean = 0.348523, s.e. = 0.009115**, against the incumbent's `0.311981 +/- 0.025353`. That is above
`0.337334`, so this is a **discard** — the first unambiguous verdict of the experiment.

The smoothness lever worked, and overshot spectacularly. `action_slew` fell from 0.1257 to 0.0747, comfortably
the smoothest policy of any iteration and well under the baseline's 0.1022 — a `-0.015` gain in the composite,
slightly more than predicted. Everything else collapsed to pay for it. `orient_rmse` rose from 0.2066 to
0.2405 (worse than the baseline's 0.2192, and worse than any previous iteration), `hold_err` from 0.1768 to
0.2140, `settle_time` from 0.115 s to 0.153 s, and `success` fell from 0.812 to 0.737. The drop rate went the
wrong way too, from 0.0449 back up to 0.0856, undoing all of iteration 2's containment gain. Net: `-0.015` of
smoothness bought `+0.034` of orientation and `+0.041` of drops.

The mechanism is straightforward in hindsight. This task is manipulated entirely through repeated
make-and-break finger contacts — the hand *has* to move its fingers to turn the cube, and every one of those
contact cycles registers as action rate. Penalizing action rate at `-0.20` therefore does not penalize
"chatter" specifically; it penalizes manipulation itself. The optimizer found the obvious solution: stop
manipulating. And a hand that stops working its fingers also stops actively re-cradling the cube, which is why
the drops came back even with `keep_held` still at `1.5`.

Because the two levers were paired, this run cannot separate their contributions. Both plausibly push the same
way — a lower `init_std` also reduces action variation — so the `-0.20` weight is the prime suspect but is not
proven to be the sole cause. If this direction is ever revisited, they should be split.

The useful conclusion is a bound rather than a candidate: `action_slew` around 0.075 is achievable but costs
far more than it is worth at `SMOOTH_LAMBDA = 0.3`. Smoothness is a `0.03`-scale term in this metric while
orientation is a `0.21`-scale one, so trading accuracy for smoothness is structurally a bad deal. Iteration
2's `0.126` slew is not the problem worth solving.

**What the video shows.** `videos/iter_03_discard.mp4`. The contrast with iteration 2 is stark and it is
exactly what the numbers say. The fingers are largely extended and static, held out fairly flat instead of
curling around the cube, and they no longer make the repeated working contacts that turned it. The cube sits
lower and less enveloped in the palm, and the hand looks passive — it is holding a pose rather than
manipulating. The cube's yaw barely tracks the goal switches. It is a visibly smoother policy and a visibly
worse one.

**Status.** `discard`. The incumbent baseline stands, `best_model/` is unchanged, and both `model.py` and
`train.py` are reset to the incumbent state before the next candidate (`a370b31`).

**Feedback / next.** The user chose the reward-shape lever over the observation-history one: narrow the
reorient Gaussian to `std = 0.12`. That became iteration 4.

---

### Iteration 4 — narrow the reorient Gaussian to `std = 0.12` (`6537351`)

**What was changed.** Restored iteration 2's reward (L1 `reorient_reach = -2.0`, `keep_held = 1.5`,
`action_rate = -0.05`, `init_std` back to `0.5`) and changed one parameter: the `reorient` Gaussian kernel's
`std` from `0.25` to `0.12`. This again stacks on the iteration-2 tie, with the same caveat recorded under
iteration 3.

**Why.** The idea was about the *shape* of the reward rather than its magnitude, so that it would not simply
repeat the L1 experiment. With `std = 0.25` the kernel `exp(-e^2 / std^2)` is close to flat over the whole
`+-0.6` rad target range: it barely distinguishes a cube that is close from one that is exactly on target.
Halving the width was meant to move the kernel's steep region onto the ~0.18 rad residual `hold_err` where the
error actually lives, sharpening the gradient exactly where iteration 2 was leaving accuracy behind.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.328270 | 0.211911 | 0.184208 | 0.080078 | 0.802979 | 0.102290 | 0.120935 |
| B = 101  | 0.312410 | 0.202157 | 0.166930 | 0.076172 | 0.848145 | 0.098633 | 0.113602 |
| C = 202  | 0.320002 | 0.226696 | 0.203929 | 0.056641 | 0.768311 | 0.121812 | 0.122217 |

**Mean = 0.320227, s.e. = 0.004580.** Against the incumbent's `0.311981 +/- 0.025353` the gap is `+0.0082`,
inside the noise band, so formally another **tie** and the baseline stands.

The formal verdict understates what happened. Measured against iteration 2 — the configuration this was built
on and meant to improve — it is a clear regression: `0.3202` against `0.2893`, a `+0.031` step backwards that
is more than four times iteration 2's own s.e. The narrower kernel did not buy the accuracy it was supposed to
buy. `orient_rmse` went slightly the *wrong* way (0.2136 against iteration 2's 0.2066) and `hold_err` likewise
(0.1850 against 0.1768). What it did instead was raise the drop rate from 0.0449 to 0.0710, and that accounts
for essentially the whole regression.

The likely explanation is that at `std = 0.12` the kernel is nearly zero over most of the error range the
policy actually encounters early in an episode — a 0.3 rad error scores `exp(-6.25) ~= 0.002`. The dense
signal that used to guide the approach from far away is gone, leaving the L1 term as the only gradient over
most of the range and turning the Gaussian into a narrow bonus that only pays out at the very end. That
sharpens the incentive to lunge for the target, which is precisely the behavior that shakes the cube loose.
Iteration 1 taught that a constant-gradient pull raises drops; this narrowed the one term that was counteracting
it, so it is really the same lesson arriving from the other side.

Note the trend in the s.e. column: 0.0254, 0.0097, 0.0069, 0.0091, 0.0046. Every candidate family since
iteration 1 trains far more reproducibly than the baseline. The noise band that keeps blocking these
candidates belongs to the incumbent alone.

**What the video shows.** `videos/iter_04_tie.mp4`. Broadly the iteration-2 strategy — fingers curled and
actively working the cube, thumb pinning it — but the containment is visibly looser: the cube rides a little
lower and less deeply cupped than in iteration 2, and the reaching motions look more abrupt, with the fingers
making larger committed pushes rather than the steady incremental work of iteration 2. That is the lunging
behavior the drop-rate number reports.

**Status.** `tie` against the incumbent (and a regression against iteration 2). The baseline stands,
`best_model/` is unchanged, and `model.py` is reset to the incumbent before the next candidate.

**State of the search after five iterations.** No candidate has yet cleared the keep threshold of `0.286628`.
Iteration 2 remains the strongest configuration measured (`0.289264 +/- 0.006886`, better than the baseline on
all six sub-metrics) but is unresolvable under this protocol. Three things have been learned about the reward:
the L1 term buys accuracy and costs drops (iter 1); a heavier `keep_held` pays that cost back with interest
(iter 2); and both attempts to push further on a *reward weight or width* — heavier smoothness (iter 3),
narrower kernel (iter 4) — have made things worse by disturbing the same reach/hold balance. The reward-tuning
direction looks close to exhausted. The untried levers are the observation set and the learning setup.

**Feedback / next.** The user asked what a larger network would do. The argument against it was that nothing
in the evidence points at capacity — the failures have all been reward-balance failures with coherent,
well-executed behavior, the input is only 63-dim into `(512, 256, 128)`, and the frozen compute budget means a
larger network gets the same samples and fewer gradient steps, while needing a coupled learning-rate change.
The user accepted that reasoning and chose the observation-history option. That became iteration 5.

---

### Iteration 5 — 3-step observation history on `yaw_err` and `cube_ang_vel` (`8459f46`)

**What was changed.** Restored iteration 2's reward (L1 `reorient_reach = -2.0`, `keep_held = 1.5`, everything
else baseline) and set `history_length=3` on two observation terms: `yaw_err` and `cube_ang_vel`. `mjlab`'s
`ObservationTermCfg` supports this natively; the circular buffer holds the current step plus the two previous
ones and is flattened into the observation, so the actor observation grows from 63 to 71 dims (`yaw_err` 1 -> 3,
`cube_ang_vel` 3 -> 9). Verified with `prepare.py` before training: `actor_obs_dim = 71`. `train.py` untouched.

**Why.** Every previous iteration changed what the policy is *paid*; this one changes what it *knows*. From a
single frame the policy cannot tell whether the cube is rotating toward the target or has already passed it —
it sees an instantaneous error and an instantaneous angular velocity, but not how the error is evolving. That
is exactly the information a controller needs to avoid overshooting and to damp out a residual offset, and
"lunges at the target, then parks at an offset" was the behavior the videos kept showing. Two past steps is
enough to give a finite-difference view of the error derivative.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.265072 | 0.202792 | 0.164598 | 0.022461 | 0.823730 | 0.114575 | 0.132731 |
| B = 101  | 0.255350 | 0.194187 | 0.162602 | 0.020508 | 0.828369 | 0.110737 | 0.135516 |
| C = 202  | 0.251661 | 0.190161 | 0.146810 | 0.024414 | 0.857178 | 0.115361 | 0.123618 |

**Mean = 0.257361, s.e. = 0.004000**, against the incumbent's `0.311981 +/- 0.025353`. The gap is `-0.0546`,
more than twice `sem_best`, so this is a **keep** — the first of the experiment, and by a clear margin rather
than a hair.

The improvement is `-17.5%` on the selection metric and it is not concentrated in one lucky seed: the *worst*
of the three seeds (0.2651) beats the baseline's *best* seed (0.2622) almost exactly, and beats the baseline
mean by 0.047. The s.e. of 0.0040 is the tightest of the experiment.

Where it came from is worth recording precisely, because it is not what the hypothesis predicted. The
hypothesis was about accuracy near the target, and accuracy did improve: `orient_rmse` 0.2192 -> 0.1957,
`hold_err` 0.1893 -> 0.1580 (the best of any iteration, a residual of ~9 deg against the baseline's ~11), and
`success` 0.781 -> 0.836. But the single largest contribution is the **drop rate**, which fell from 0.0622 to
0.0225 — better than iteration 2's 0.0449, which had been the best so far and which came from a reward term
explicitly designed to prevent drops. Knowing which way the cube is already turning apparently helps the
policy keep it more than it helps the policy aim it, which in hindsight makes sense: most drops happen when
the hand pushes a cube that is already moving.

Accounting against the baseline: orientation `-0.0234`, drops `-0.0397`, smoothness `+0.0086`. The smoothness
regression is real (`action_slew` 0.1022 -> 0.1306, the busiest policy of the experiment) and it is simply not
expensive at `SMOOTH_LAMBDA = 0.3`. Iteration 3 established that trying to buy it back costs far more than it
returns, so it is being left alone deliberately.

Against iteration 2 specifically — the reward this was built on — the history is worth `-0.0319`, which
retroactively justifies having kept that unresolved configuration alive.

**What the video shows.** `videos/iter_05_keep.mp4` (also `best_model/policy.mp4`). The clearest containment
of the whole experiment: the cube sits high and square in the palm, deeply cupped, with the fingers curled
underneath and around it rather than pushing at its face, and it stays there through every goal switch. The
lunging of iteration 4 is gone — the reorientation is a steady, continuous turn with the fingers re-gripping
as they go, and the cube tracks the goal without visible overshoot-and-return. The target and current yaw
arrows stay overlapped for nearly the entire rollout. The fingers are still busy, which is where the
`action_slew` of 0.131 comes from, but it now reads as continuous manipulation rather than the idle chatter of
iteration 1.

**Status.** **`keep`** — the new confirmed best. `best_model/` refreshed with the seed-A checkpoint
(`model.pt`), the model card, and `policy.mp4`.

**Feedback / next.** The user asked to extend the history to 5 steps and add `cube_quat` to the terms carrying
it, and separately observed from the video that the hand does not appear to manipulate the cube with its
fingers or fingertips but rather to align it with whole-hand movements/oscillations — a suspected reward
workaround.

That observation was checked directly with a one-off per-joint diagnostic on `best_model/model.pt`
(256 envs at the eval seed; scratch script, not added to the repo). The whole-hand part does not hold up:

| group | mean `|action|` | share of total step-to-step action change |
|---|---|---|
| wrist (1 joint) | 0.235 — the lowest of all 17 | 4.2% |
| thumb (4) | 0.452 | 21.3% |
| fingers (12) | 0.504 | 74.5% |

The wrist travels 0.222 rad over an entire rollout, and structurally it could not produce the behavior anyway:
`right_wrist` is a hinge about `(-1, 0, 0)`, a flexion/extension axis perpendicular to the palm normal, and the
hand is welded at its base, so there is no whole-hand yaw available at all.

The instinct behind the observation is nonetheless correct, about a different joint set. The magnitude is
concentrated in the **abduction** joints — `right_r-abd` 0.70, `right_m-abd` 0.69, `right_i-abd` 0.37,
`right_p-mcp` 0.90 — while the distal `pip` joints sit at 0.38-0.44. Abduction swings the fingers sideways
across the palm, so the policy is sweeping the cube around with the *sides* of the fingers as a group rather
than rolling it with the fingertips. That is still a shortcut relative to real finger gaiting; it is executed
by lateral finger sweeps, not by hand oscillation, and the two look similar on video. Worth returning to as a
target for a future iteration.

---

### Iteration 6 — history to 5 steps, `cube_quat` added to the history terms (`6898980`)

**What was changed.** On the new best (iteration 5): `history_length` raised from `3` to `5` on `yaw_err` and
`cube_ang_vel`, and `history_length=5` added to `cube_quat`. Actor observation dim `71 -> 95`, verified with
`prepare.py` before training. Nothing else touched.

**Why.** Iteration 5 established that temporal information was the binding constraint — two past steps were
worth `-0.032` against iteration 2. The open question was whether the policy was still information-limited or
whether a 3-frame window already saturates what it can use. Widening the window to 5 and adding the cube's own
orientation history was the cheapest way to find the ceiling of the only direction that has produced a keep.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.348755 | 0.224294 | 0.197029 | 0.082031 | 0.769287 | 0.128018 | 0.141434 |
| B = 101  | 0.323961 | 0.229869 | 0.206441 | 0.055664 | 0.737305 | 0.141831 | 0.128092 |
| C = 202  | 0.282316 | 0.212445 | 0.177968 | 0.030273 | 0.802979 | 0.126973 | 0.131992 |

**Mean = 0.318344, s.e. = 0.019384**, against the best's `0.257361 +/- 0.004000`. That is `+0.061` — more than
fifteen times `sem_best` — so this is a clear **discard**. It is worse than the *baseline*, and every
sub-metric regressed: `orient_rmse` 0.1957 -> 0.2222, `hold_err` 0.1580 -> 0.1938, `drop_rate` 0.0225 ->
0.0560, `success` 0.836 -> 0.770.

So the answer to the question is emphatic: the policy was not information-limited at 3 frames, and more
history actively hurts. Two things plausibly drive that, and this run cannot separate them because the window
width and the extra term were changed together. First, the observation grew by 34% (71 -> 95 dims) against a
frozen compute budget and an unchanged network, so the same 400 iterations now have to learn a wider input
with the same samples. Second, `cube_quat` is the worst candidate for a history buffer here: it is 4
dimensions of largely redundant information (the yaw is already extracted into `yaw_err`, and the cube's tilt
barely changes while it is cradled), carrying `+-0.01` observation noise on each of 5 copies, so 16 of the 24
new dimensions are mostly noise.

The seed spread is the other tell: s.e. jumped from 0.0040 to 0.0194, the second-noisiest iteration of the
experiment after the baseline, and the seeds ranged over 0.066. Iteration 5's tight agreement was a sign of a
well-conditioned learning problem; this undid it. Seed C at 0.2823 was not catastrophic, which suggests the
configuration is trainable but no longer reliably so.

**What the video shows.** `videos/iter_06_discard.mp4`. The regression is visible as a loss of the containment
that made iteration 5 good: the fingers sit splayed wide and flatter, the cube rides lower and is no longer
deeply cupped, and the deliberate re-gripping motion of iteration 5 is replaced by looser, less coordinated
sweeps. The yaw arrows separate visibly at several goal switches, which they almost never did in iteration 5.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` is unchanged, and `model.py` is
reset to the iteration-5 state before the next candidate (`d6aea83`).

**Feedback / next.** The user chose to act on the abduction finding: add a small penalty on abduction-joint
deviation from the grasp pose. That became iteration 7.

---

### Iteration 7 — penalize finger abduction deviation at `-0.15` (`416a380`)

**What was changed.** On the iteration-5 best, a new reward term in `model.py`. `joint_deviation_l2` was
written from scratch — squared deviation of selected joints from their default pose, resolved through a
`SceneEntityCfg` so the joint ids are looked up once at setup — and added as `abduction_deviation` with weight
`-0.15`, restricted to the four finger abduction joints `right_{i,m,r,p}-abd`. The thumb's `t-abd` was
deliberately excluded: thumb abduction is opposition, i.e. what pins the cube against the palm, not part of
the sweeping shortcut. Nothing else changed.

**Why.** The per-joint diagnostic recorded under iteration 6 showed the reorientation is driven mostly by
lateral abduction sweeps rather than fingertip flexion — the cube is shoved sideways by the flanks of the
fingers instead of being rolled. Making lateral travel expensive was meant to leave fingertip flexion as the
cheap way to turn the cube, i.e. to buy a qualitatively more dexterous strategy. It was also framed in advance
as a genuinely two-sided experiment: if the error held while the abduction share fell, the strategy had really
changed; if the error blew up, the sweeping was load-bearing and the task needs it.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.363338 | 0.228797 | 0.203814 | 0.094727 | 0.766357 | 0.117271 | 0.132715 |
| B = 101  | 0.335591 | 0.222852 | 0.195152 | 0.075195 | 0.769775 | 0.131470 | 0.125146 |
| C = 202  | 0.299592 | 0.216342 | 0.190069 | 0.040039 | 0.773926 | 0.125908 | 0.144036 |

**Mean = 0.332840, s.e. = 0.018453**, against the best's `0.257361 +/- 0.004000`. That is `+0.075`, so a clear
**discard** — and, like iteration 6, worse than the baseline.

The interesting part is that the intervention *worked mechanically*. Re-running the per-joint diagnostic on
this policy's seed-A checkpoint and comparing with iteration 5:

| quantity | iteration 5 (best) | iteration 7 |
|---|---|---|
| mean `|action|`, abduction (i,m,r,p) | 0.556 | 0.454 (-18%) |
| mean `|action|`, distal `pip` flexion | 0.414 | 0.462 (+12%) |
| abduction / pip ratio | 1.34 | 0.98 |

So the policy really did shift away from lateral sweeping and toward fingertip flexion, which is exactly what
the term was designed to do — and it got worse at the task anyway. `orient_rmse` rose 0.1957 -> 0.2227 and
`drop_rate` rose 0.0225 -> 0.0700, i.e. the new strategy is worse at *both* turning the cube and holding on to
it. That is the second branch of the experiment, and it is a real finding rather than a failed tuning attempt:
**the abduction sweep is load-bearing**. With this hand geometry, these PD gains, this action scale and a 4.4
cm cube resting in a cupped palm, sweeping the cube with the sides of the fingers is not a reward exploit that
happens to score well — it is how this system can actually rotate the object. Fingertip rolling of the kind
the term was pushing toward needs precise, high-bandwidth control of individual contact points, and at
`HAND_KP = 3.0` with a 2.5 N.m torque limit the hand does not have the authority for it.

The seed spread widened again (s.e. 0.0185 against the best's 0.0040), the same signature seen in iteration 6:
constraining the strategy the policy had found makes the learning problem harder and less reproducible.

**What the video shows.** `videos/iter_07_discard.mp4`. The penalty is plainly visible — the fingers stay
much closer together laterally, no longer splaying sideways across the palm, and they curl and uncurl more
than they sweep. It does look more like a hand trying to roll an object. But the cube is visibly less
securely cupped, sits lower, and tips more, and the reorientation is slower and less complete. It is the more
dexterous-looking motion and the worse policy.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `model.py` reset to
the iteration-5 state (`04f7848`).

**Feedback / next.** The user chose to ease `keep_held` from `1.5` to `1.0`. That became iteration 8.

---

### Iteration 8 — ease `keep_held` from `1.5` to `1.0` (`3c59e8f`)

**What was changed.** One number on the iteration-5 best: the `keep_held` reward weight, `1.5 -> 1.0`.

**Why.** The `1.5` weight was set in iteration 2, when drops were the dominant problem (6.2% at baseline) and
the L1 term was making them worse. By iteration 5 the drop rate had fallen to 2.2% and the error budget had
become `0.196` orientation against `0.022` drops, so the anti-drop term looked over-weighted for the regime it
was now operating in — plausibly holding the cube more rigidly than the score requires and costing rotation
authority. Unlike iterations 6 and 7, which added constraints and both failed, this one *removes* pressure,
which is the direction that had been working.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.316005 | 0.218341 | 0.189440 | 0.060547 | 0.773193 | 0.123545 | 0.123726 |
| B = 101  | 0.301713 | 0.208636 | 0.180774 | 0.056641 | 0.803955 | 0.102705 | 0.121457 |
| C = 202  | 0.279430 | 0.200866 | 0.167784 | 0.039062 | 0.828125 | 0.105381 | 0.131671 |

**Mean = 0.299049, s.e. = 0.010642**, against the best's `0.257361 +/- 0.004000`. That is `+0.042`, a
**discard**.

The hypothesis was wrong in an informative way. Easing the anti-drop weight did exactly what it says on the
tin — the drop rate more than doubled, 0.0225 -> 0.0521 — but it bought **nothing** in exchange:
`orient_rmse` got *worse*, 0.1957 -> 0.2093, and so did `hold_err`, 0.1580 -> 0.1793, and `success` fell from
0.836 to 0.802. There was no containment-for-rotation trade to be had. That is the part worth remembering:
`keep_held = 1.5` is not merely buying a low drop rate that could be spent elsewhere, it is what makes the cube
sit stably enough in the palm to be turned accurately at all. A cube that is slipping is both more likely to
fall out and harder to aim, so the two error terms move together rather than trading against each other.

Combined with iterations 6 and 7 this closes off the neighborhood of the iteration-5 configuration fairly
convincingly. Adding information hurt it, constraining its strategy hurt it, and relaxing its grip hurt it.
Three different directions, three discards, each worse than the incumbent by well more than the noise.

**What the video shows.** `videos/iter_08_discard.mp4`. Closest of the recent discards to the iteration-5
behavior — the fingers still curl and work the cube in the same style — but the cube is noticeably less
settled: it rides lower in the palm, shifts around between goals, and is caught rather than cradled at several
points. The reorientation is correspondingly less crisp, with the yaw arrows separating at the goal switches.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `model.py` reset to
the iteration-5 state (`2084604`).

**Feedback / next.** The user rejected the suggestion to wrap up — "we are far from having a solid result" —
and proposed two further levers: widening the reorient kernel to `0.35` and changing the entropy coefficient.
These were split into two iterations rather than run together, on the precedent of iteration 3, where pairing
two levers produced a discard that could not be attributed to either. Iteration 9 is the kernel; the entropy
change is queued behind it.

---

### Iteration 9 — widen the reorient Gaussian to `std = 0.35` (`9d9f59a`)

**What was changed.** One parameter on the iteration-5 best: the `reorient` Gaussian kernel's `std`,
`0.25 -> 0.35`.

**Why.** This is the mirror image of iteration 4, and better founded than that attempt was. Narrowing to
`0.12` failed because the kernel went effectively to zero across the error range the policy actually traverses
(a 0.3 rad error scores `exp(-6.25)`), stripping out the dense guidance that steers the approach and leaving
the cube to be lunged at. Widening should do the opposite. It is also a better idea now than it would have
been at the baseline: with the L1 term supplying a constant-magnitude gradient near zero since iteration 2,
this kernel no longer needs to sharpen the endgame at all — its only remaining job is approach guidance over
the full `+-0.6` rad target range, which a wider kernel does better.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.314785 | 0.224971 | 0.199166 | 0.047852 | 0.747559 | 0.129961 | 0.139876 |
| B = 101  | 0.265782 | 0.194376 | 0.157897 | 0.032227 | 0.844971 | 0.106533 | 0.130597 |
| C = 202  | 0.268279 | 0.198804 | 0.165935 | 0.031250 | 0.823975 | 0.119834 | 0.127418 |

**Mean = 0.282949, s.e. = 0.015934**, against the best's `0.257361 +/- 0.004000`. The gap is `+0.026`, so a
**discard** — but the closest-run discard of the four, and the seed structure matters here.

Seeds B and C landed at 0.2658 and 0.2683, only ~0.010 behind the incumbent and better than every
configuration in the experiment other than iteration 5 itself. Seed A landed at 0.3148, an outlier that is
0.049 worse than its own siblings and the sole reason the mean sits where it does. Its sub-metrics show a
genuinely worse policy rather than a scoring artifact — `orient_rmse` 0.2250 and `success` 0.748 against
B/C's ~0.196 and ~0.83 — so this is not a fluke of the evaluation but a training run that ended up in a worse
place. The honest reading is that the wider kernel is roughly neutral-to-slightly-negative on this
configuration and additionally makes training less reliable: s.e. 0.0159, four times the incumbent's.

That said, the directional hypothesis was not refuted the way iteration 4's was. Iteration 4 (narrow) hurt
every seed and raised drops sharply; iteration 9 (wide) keeps drops low (0.0371, second-best of the
experiment) and two of three seeds land close to the best. The kernel width appears to be near-flat in the
region `0.25-0.35`, with `0.25` still the better setting, and the search is not going to be won here.

**What the video shows.** `videos/iter_09_discard.mp4` (seed A, the outlier seed). The cube is held
reasonably well but is visibly tipped off-square in several frames, rocking onto an edge rather than sitting
flat in the palm as it does in iteration 5, and the yaw tracking is looser through the goal switches. The
fingers work continuously in the iteration-5 style. It looks like a slightly degraded version of the best
policy rather than a different strategy, which is consistent with a reward change that shifted the balance
without changing what the policy is trying to do.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `model.py` reset to
the iteration-5 state.

**Feedback / next.** The user approved running the queued entropy change. That became iteration 10.

---

### Iteration 10 — raise `entropy_coef` to `0.015` (`0578851`)

**What was changed.** The first change to `train.py` in the entire experiment: `config_pars["entropy_coef"]`
from `0.005` to `0.015`. `model.py` left at the iteration-5 best.

**Why.** Iterations 6-9 all changed what the policy is *asked to do* — more information, a constrained
strategy, a looser grip, a wider kernel — and all four landed worse than iteration 5 by more than the noise.
That pattern is evidence that the reward is not the binding constraint and that iteration 5 sits in a local
optimum the reward cannot be nudged out of. A higher entropy coefficient changes *how the policy searches*
instead: it sustains exploration deeper into the fixed 400-iteration budget rather than committing early to
the finger-sweep strategy and spending the rest of the budget refining it. It was the one lever with a
plausible mechanism for reaching a different solution basin.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.281695 | 0.222445 | 0.192642 | 0.021484 | 0.748535 | 0.194639 | 0.125888 |
| B = 101  | 0.311897 | 0.228774 | 0.204037 | 0.040039 | 0.708496 | 0.186416 | 0.143615 |
| C = 202  | 0.322853 | 0.244476 | 0.222081 | 0.041016 | 0.660889 | 0.244854 | 0.124539 |

**Mean = 0.305482, s.e. = 0.012307**, against the best's `0.257361 +/- 0.004000`. That is `+0.048`, a
**discard**.

The failure mode is distinctive and worth recording, because it is not the one the previous four discards
showed. Containment was preserved — `drop_rate` 0.0342, close to the incumbent's 0.0225 and better than every
other iteration except 5 — and smoothness was untouched (`action_slew` 0.1313 against 0.1306). What collapsed
was the *reorientation* itself: `settle_time` nearly doubled, 0.1136 s -> 0.2086 s, by far the worst of the
experiment, and `success` fell from 0.836 to 0.706, also the worst. `orient_rmse` rose to 0.2319.

In other words, the extra entropy did not find a different strategy; it produced a *tentative* version of the
same one. The policy still cradles the cube well but no longer commits to turning it, dithering after each
goal switch instead of driving the cube over. This is what a persistently high-entropy policy looks like on a
task where the payoff comes from decisive contact: the exploration bonus keeps the action distribution wide,
the mean action stays hedged, and a task that needs committed pushes gets hesitant ones. Note that the
smoothness metric does not catch this at all — the policy is exactly as busy as before, just less effective —
which is a reminder that `action_slew` measures activity, not purpose.

There is no sign here that a better basin exists nearby and was merely being missed for want of exploration.
More search produced a worse policy of the same family, not a different family.

**What the video shows.** `videos/iter_10_discard.mp4`. The cube is held securely and sits deep in the palm
throughout — containment genuinely looks as good as iteration 5. But the fingers are held more upright and
extended, doing much less lateral work against the cube, and the cube's orientation changes noticeably less
across the rollout: it drifts toward each target rather than being turned onto it. Watching it next to
iteration 5, the difference reads as reluctance rather than incapacity.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `train.py` reset to
the baseline learning setup (`bdc07f1`).

**Feedback / next.** The user chose to try the learning rate first and network capacity after. That became
iterations 11 and 12.

---

### Iteration 11 — lower `learning_rate` to `3e-4` (`953286d`)

**What was changed.** `config_pars["learning_rate"]`, `1e-3 -> 3e-4`, on the iteration-5 best with
`entropy_coef` back at its baseline `0.005`.

**Why.** `1e-3` is high for PPO. The `adaptive` KL schedule is a reactive guard — it shrinks the rate *after*
an update has already moved the policy too far — so a high base rate can let the policy repeatedly overshoot
and be pulled back rather than settle. A lower base rate should let it refine the sweep strategy within the
same 400 iterations. This also runs in the opposite direction from iteration 10: that loosened the search and
produced a hesitant policy, so sharpening it was the natural complement.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.311826 | 0.214376 | 0.182640 | 0.061523 | 0.800293 | 0.126240 | 0.119753 |
| B = 101  | 0.297032 | 0.210856 | 0.180850 | 0.051758 | 0.797363 | 0.128384 | 0.114725 |
| C = 202  | 0.285844 | 0.205044 | 0.171676 | 0.041992 | 0.804932 | 0.123657 | 0.129358 |

**Mean = 0.298234, s.e. = 0.007524**, against the best's `0.257361 +/- 0.004000`. That is `+0.041`, a
**discard**.

Unlike iteration 10, nothing dramatic broke: `settle_time` (0.126 s) and `success` (0.801) are close to the
incumbent's, and `action_slew` actually improved to 0.1213 (from 0.1306), the best of any post-iteration-5
candidate. The loss is spread thinly instead — `orient_rmse` 0.1957 -> 0.2101, `hold_err` 0.1580 -> 0.1784,
and `drop_rate` 0.0225 -> 0.0518, with the drop term contributing about `+0.029` of the `+0.041` gap. The
policy is a little smoother and a little worse at everything that matters.

The most likely reading is simply that the budget is fixed. At `3e-4` the policy is still improving when the
400 iterations run out, so it is an under-trained version of the same controller rather than a better-converged
one. That is consistent with the smoothness gain: a less-converged policy commits less hard, which reads as
smoother and also as worse at holding the cube. It is also consistent with the seed ordering being identical to
iteration 5's (A worst, C best), i.e. no change in the character of the solution, just less of it.

This is worth stating plainly for the record: the learning rate could not be tested properly here. Testing it
fairly would require extending `MAX_ITERATIONS`, which is frozen, so what was measured is "lower rate at a
fixed budget", not "lower rate". The result argues that `1e-3` is well matched to the 400-iteration budget,
which is a narrower conclusion than "1e-3 is the right learning rate".

**What the video shows.** `videos/iter_11_discard.mp4`. Very close to iteration 5 in style — the same
cupping, the same continuous lateral finger work — but slightly slack: the cube sits marginally lower, is
re-caught rather than held through a couple of the goal transitions, and the turns are a touch less complete.
There is no new behavior here, just a slightly less finished version of the best policy, which is exactly what
an under-trained run looks like.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `train.py` reset to
the baseline learning setup.

**Feedback / next.** The user approved running the queued capacity change. That became iteration 12.

---

### Iteration 12 — widen the network to `(1024, 512, 256)` (`037c22a`)

**What was changed.** `config_pars["hidden_dims"]`, `(512, 256, 128) -> (1024, 512, 256)`, for both actor and
critic. `learning_rate` deliberately left at `1e-3` rather than paired with the lower rate originally
suggested: iteration 11 had just shown `3e-4` under-trains at this budget, so pairing them would have masked
the capacity effect and reintroduced the iteration-3 confound.

**Why.** By elimination. The reward has been ruled out (iterations 1-4, 8, 9), the observation set has been
ruled out (5, 6), the strategy cannot be constrained (7), and the search dynamics have been ruled out (10, 11).
That leaves representational capacity as the last in-scope candidate for the binding constraint. The argument
against it made at iteration 5 — a 71-dim input does not obviously need more than `(512, 256, 128)` — still
holds, but the evidence has shifted enough to make it worth testing rather than assuming.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.330916 | 0.229429 | 0.201153 | 0.065430 | 0.756592 | 0.137339 | 0.120192 |
| B = 101  | 0.268824 | 0.209669 | 0.175850 | 0.024414 | 0.794922 | 0.136128 | 0.115803 |
| C = 202  | 0.267624 | 0.196150 | 0.156736 | 0.032227 | 0.852051 | 0.107310 | 0.130828 |

**Mean = 0.289121, s.e. = 0.020900**, against the best's `0.257361 +/- 0.004000`. That is `+0.032`, a
**discard** — but with the widest seed spread since the baseline itself, and the spread is the finding.

The prediction made before the run was that a fixed-budget capacity increase would either show the iteration-11
signature (thin losses everywhere, no behavioral change, ambiguous) or a clean "capacity does not help". It
showed neither cleanly, and the honest answer is the ambiguous one, leaning toward *unreliable training*
rather than *useless capacity*:

- Seed C reached `orient_rmse` 0.1962, matching the incumbent's 0.1957, and `success` 0.852, which actually
  **beats** the incumbent's 0.836 — the best success rate recorded in the experiment. Its composite of 0.2676
  is only 0.010 behind the best.
- Seed B is right behind it at 0.2688, with the second-lowest drop rate of the experiment (0.0244).
- Seed A collapsed to 0.3309, with `drop_rate` 0.0654 (nearly triple its siblings) and `success` 0.757.

So two of three runs landed essentially at incumbent quality and one landed badly, which is what an
under-constrained optimization looks like at a fixed budget, not what a capacity ceiling looks like. A network
that genuinely could not represent a better solution would fail consistently; this one succeeds or fails
depending on the seed. The wider network has more parameters to fit from the same 2048x32x400 samples, so it is
plausibly both slower to converge and more sensitive to initialization.

What this does *not* support is the idea that more capacity unlocks anything. Even the good seeds only match
the incumbent; none of them beat it on the composite. The most that can be claimed is that `(1024, 512, 256)`
is roughly as good as `(512, 256, 128)` when training goes well, and worse when it does not — so the smaller
network is the right choice at this budget. Testing capacity properly would need a longer budget, which is
frozen, the same limitation that made iteration 11 uninterpretable.

**What the video shows.** `videos/iter_12_discard.mp4` (seed A, the failed seed). The cube is noticeably
less well seated than in iteration 5 — it tips onto an edge at several points, sitting cocked in the palm
rather than square, and one goal transition is a visible scramble to recover it rather than a turn. The finger
work is otherwise the familiar sweep pattern. Since this is the outlier seed, the video is not representative
of the configuration as a whole; seeds B and C would look much closer to the incumbent.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `train.py` reset to
the baseline network (`eff6b08`).

**Feedback / next.** The user chose to run `num_learning_epochs 5 -> 8`. That became iteration 13.

---

### Iteration 13 — raise `num_learning_epochs` to `8` (`17f267b`)

**What was changed.** `config_pars["num_learning_epochs"]`, `5 -> 8`, on the iteration-5 best with everything
else at baseline.

**Why.** Iterations 11 and 12 both ran into the same wall: the sample budget is frozen, so a lower learning
rate and a bigger network each ended up under-trained rather than properly tested. More epochs is the one
remaining knob that extracts *more* optimization from the same samples instead of less — each collected batch
is reused three more times — with the adaptive KL schedule acting as the guard against the extra passes
pushing the policy too far.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.302323 | 0.219298 | 0.189371 | 0.043945 | 0.779297 | 0.129014 | 0.130268 |
| B = 101  | 0.292246 | 0.205138 | 0.174093 | 0.047852 | 0.821045 | 0.109766 | 0.130856 |
| C = 202  | 0.344211 | 0.227696 | 0.202659 | 0.076172 | 0.755127 | 0.132163 | 0.134476 |

**Mean = 0.312927, s.e. = 0.015910**, against the best's `0.257361 +/- 0.004000`. That is `+0.056`, a
**discard**, and the worst of the four learning-setup attempts.

The mechanism appears to be over-fitting to each batch rather than better use of it. Every seed is worse than
the incumbent on every error metric, with drops taking the largest hit (0.0225 -> 0.0560), and the seed spread
is wide (0.052 between best and worst). Reusing an on-policy batch eight times pushes the policy further from
the data-collecting policy than five passes do; the adaptive KL schedule reacts by cutting the learning rate,
which means the extra epochs are partly self-cancelling, and what survives is a policy fitted more tightly to
each batch's particular contact events. On a contact-rich task where consecutive batches differ substantially,
that is a recipe for a worse policy, not a better-optimized one. The failure is not the under-training
signature of iterations 11 and 12 — it is a distinct, more decisive negative.

That also closes the "extract more from the frozen budget" idea. Fewer samples per update (11, 12) under-trains;
more passes per sample (13) over-fits. The baseline's `lr = 1e-3`, `(512, 256, 128)`, 5 epochs sit at a
reasonable point for this budget, and the learning setup is not where this task's headroom is.

**What the video shows.** `videos/iter_13_discard.mp4`. Much like the incumbent to look at — the same cupped
grasp and the same lateral finger sweeps — but with the cube handled more roughly: it is pushed further out of
the palm on each turn and recovered rather than controlled, and it does not settle as square between goals.
Nothing qualitatively new; a coarser version of the same controller.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `train.py` reset to
the baseline learning setup (`7bd5cbd`).

**Feedback / next.** The user asked to combine the kernel change and the network change to see whether they
work better together. That became iteration 14.

---

### Iteration 14 — wider kernel (`std = 0.35`) combined with the wider network (`1024, 512, 256`) (`9f15702`)

**What was changed.** Both at once, on the iteration-5 best: `reorient` Gaussian `std` `0.25 -> 0.35` in
`model.py` (iteration 9's change) and `hidden_dims` `(512, 256, 128) -> (1024, 512, 256)` in `train.py`
(iteration 12's change).

**Why, and why pairing is legitimate here.** Elsewhere in this experiment pairing has been avoided, because
two simultaneous unknowns produce an uninterpretable result — that was iteration 3's lesson. This case is the
exception: both components have already been measured on their own against the same incumbent (iteration 9 at
`+0.026`, iteration 12 at `+0.032`), so the combination does not add unknowns. It isolates the **interaction**
term. If the effects were independent, the additive prediction is `0.257361 + 0.0256 + 0.0318 = 0.3147`;
anything materially below that is evidence of a real interaction.

The mechanism proposed in advance: iteration 12's failure was seed-dependent instability rather than
consistent weakness — seeds B and C reached incumbent quality while seed A collapsed — which is the signature
of a network under-constrained by its learning signal. A wider kernel supplies a denser reward gradient across
the whole error range. So the wider kernel was predicted to give the larger network the signal it was
starving for.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.278048 | 0.202714 | 0.170959 | 0.041016 | 0.823730 | 0.118716 | 0.114393 |
| B = 101  | 0.305751 | 0.214121 | 0.184105 | 0.057617 | 0.789551 | 0.132974 | 0.113377 |
| C = 202  | 0.290144 | 0.217926 | 0.185345 | 0.037109 | 0.777588 | 0.147412 | 0.117029 |

**Mean = 0.291314, s.e. = 0.008019**, against the best's `0.257361 +/- 0.004000`. That is `+0.034`, a
**discard**. Iteration 5 still stands.

But the prediction was right, and this is the most interesting negative result of the experiment. The additive
forecast was `0.3147`; the combination landed at `0.2913`. **The interaction term is `-0.023`** — the two
changes together are substantially better than the sum of their separate harms, and the effect is more than
five times `sem_best`, so it is not noise.

The seed-level evidence is sharper still. Seed A was the *collapse* seed in both solo runs — 0.3148 under the
wide kernel alone, 0.3309 under the wide network alone — and in combination it became the **best** of the
three at 0.2781, an improvement of 0.037 and 0.053 over its own solo results. The instability that sank both
solo attempts on that seed is gone: the spread across seeds fell to 0.028 (s.e. 0.0080) from 0.0159 and 0.0209
in the solos. So the wider kernel really did stabilize the wider network, exactly as hypothesized. There is
also a clean secondary effect: `action_slew` dropped to 0.1149, the lowest of any configuration in the
experiment other than the deliberately over-smoothed iteration 3, worth about `-0.005` in the composite.

What the interaction could not do is overcome the size of the deficit it started from. Both components cost
roughly `+0.03` on their own, and a `-0.023` interaction recovers most of one of them but not both. Every
error metric remains worse than the incumbent's — `orient_rmse` 0.2116 against 0.1957, `drop_rate` 0.0452
against 0.0225 — so the combined controller is a stable, smooth, and genuinely mediocre policy rather than an
unstable one.

The finding worth carrying forward is methodological: in this system the learning setup and the reward shape
are **not** independent, and testing them one at a time systematically understates what a matched pair can do.
That is a real limitation of the one-change-per-iteration protocol, and it was only visible because both solo
measurements existed to compare against.

**What the video shows.** `videos/iter_14_discard.mp4`. Visibly the calmest policy of the experiment — the
finger motion is smooth and unhurried, with none of the frantic quality of the earlier candidates, which is
the low `action_slew` made visible. The cube is held securely and squarely. But the turns are slow and often
incomplete: the hand works the cube gently toward each target and frequently runs out of time before arriving,
which is what the 0.133 s `settle_time` and the 0.797 success rate report. It is a policy that looks better
than it scores.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `model.py` and
`train.py` both reset to the iteration-5 state (`2d18d8f`).

**Feedback / next.** The user chose to extend the pairing with a heavier grip. That became iteration 15.

---

### Iteration 15 — iteration 14's pairing plus `keep_held` raised to `2.0` (`cd66a84`)

**What was changed.** Iteration 14's configuration restored (reorient `std = 0.35`, network
`(1024, 512, 256)`) and one further change on top: `keep_held` weight `1.5 -> 2.0`.

**Why.** Iteration 14 produced a stable, smooth, low-slew policy whose remaining deficit against the incumbent
was concentrated in drops (0.0452 against 0.0225) and incomplete turns. `keep_held` had been tested downward
in iteration 8 — which showed it is load-bearing, since lowering it cost both drops *and* accuracy — but never
upward. The hypothesis was that iteration 14's calmer policy could afford a heavier grip in a way the
twitchier incumbent could not, and that this would close the drop half of the deficit. The odds were stated in
advance as poor: a three-way pairing chasing a `+0.034` deficit with a lever plausibly worth `-0.02`, so a tie
was the realistic best case.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.327766 | 0.238433 | 0.216835 | 0.055664 | 0.701416 | 0.169902 | 0.112229 |
| B = 101  | 0.280234 | 0.221680 | 0.190417 | 0.028320 | 0.772705 | 0.157842 | 0.100778 |
| C = 202  | 0.279197 | 0.223403 | 0.196607 | 0.022461 | 0.741943 | 0.159145 | 0.111111 |

**Mean = 0.295732, s.e. = 0.016020**, against the best's `0.257361 +/- 0.004000`. That is `+0.038`, a
**discard**, and `+0.004` against iteration 14 — i.e. flat.

The lever did what it was asked to do and it did not help. `drop_rate` fell from 0.0452 to 0.0355, and on
seeds B and C it reached 0.0283 and 0.0225 — the latter exactly matching the incumbent's drop rate, the
best containment of any non-incumbent configuration. But the gain was cancelled almost exactly by the cost:
`orient_rmse` rose 0.2116 -> 0.2278, `hold_err` 0.1801 -> 0.2013, `success` fell 0.797 -> 0.739, and
`settle_time` rose 0.133 s -> 0.162 s, the second-slowest of the experiment. `-0.010` of drops bought
`+0.016` of orientation error.

This is the same wall iteration 8 hit from the opposite side, and together the two runs bracket it cleanly.
Lowering `keep_held` to 1.0 cost drops *and* accuracy; raising it to 2.0 buys drops and loses accuracy; only
at 1.5 are both good simultaneously. The incumbent's setting is not a lucky guess but a genuine optimum of
that term, and the drop/accuracy trade-off around it is sharp in both directions.

Seed A behaved differently again (0.3278 against B and C at ~0.280), and the spread widened back to s.e.
0.0160 from iteration 14's 0.0080 — so the stabilizing effect that the kernel/network pairing bought was
partly undone by the heavier grip. `action_slew` fell further to 0.1080, the lowest of any configuration in
the experiment; at `SMOOTH_LAMBDA = 0.3` that is worth only `-0.007` and cannot pay for the rest.

**What the video shows.** `videos/iter_15_discard.mp4`. The cube is held very securely — it barely moves
relative to the palm, which is precisely what a `keep_held` of 2.0 asks for — and the fingers move slowly and
deliberately. But it is now visibly *too* gripped to turn: the fingers press and hold rather than sweep, the
cube's yaw creeps toward each target, and several goals end with the cube clearly short of the mark. Where
iteration 10 looked reluctant, this looks clamped.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; both files reset to
the iteration-5 state (`16a0a3f`).

**Feedback / next.** The user chose to reopen the `HAND_KP` question. That became iteration 16.

---

### Iteration 16 — stiffer servos: `HAND_KP = 6.0`, `HAND_KD = 0.283` (`da11245`)

**What was changed.** The servo gains, overridden in `model.py` on the iteration-5 best: `HAND_KP` from
`prepare.HAND_KP = 3.0` to `6.0`, and `HAND_KD` from `0.2` to `0.283`. `prepare.py` was not touched.

On the authority for this: `PROGRAM.md` section 3 lists `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` as free,
describing them as "a controller choice, not hardware" and saying explicitly to override them in `model.py`,
while `prepare.py`'s own comments call them frozen. The contradiction was flagged to the user at iteration 0
and they ruled the gains constant at that time; at iteration 16 they reopened it. The override lives in
`model.py` only, and the genuinely frozen `effort_limit` of 2.5 N.m still caps what the gains can deliver.

`HAND_KD` was scaled by `sqrt(2)` alongside the doubled `HAND_KP` deliberately, so the damping ratio is
unchanged. Doubling `KP` alone would have halved it, and an oscillating result would then have been
un-attributable between "stiffness is wrong" and "the servo is under-damped". Scaling both makes this one
controlled change — a stiffer hand — rather than two.

**Why.** This was the only remaining lever with a mechanism behind it. Iteration 7 established that the
policy reorients by sweeping the cube sideways with the flanks of the fingers, that forcing it toward
fingertip rolling makes it worse, and the interpretation offered then was that the hand lacks the contact
authority for fingertip manipulation at `HAND_KP = 3.0` with a 2.5 N.m limit. If that interpretation was
right, stiffer servos should buy the authority and let a better strategy emerge.

**What happened.** All three runs completed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.326574 | 0.233037 | 0.209737 | 0.060547 | 0.754639 | 0.128755 | 0.109968 |
| B = 101  | 0.273405 | 0.214830 | 0.186990 | 0.025391 | 0.780762 | 0.120146 | 0.110617 |
| C = 202  | 0.341269 | 0.224863 | 0.199870 | 0.083984 | 0.770020 | 0.124902 | 0.108074 |

**Mean = 0.313749, s.e. = 0.020613**, against the best's `0.257361 +/- 0.004000`. That is `+0.056`, a clear
**discard**, and worse than the baseline.

The hypothesis was tested directly with the per-joint diagnostic, and it failed on its own terms. If stiffness
were buying contact authority, the strategy should have shifted toward fingertip flexion. It barely moved:

| quantity | iteration 5 (`KP = 3`) | iteration 16 (`KP = 6`) | iteration 7 (forced) |
|---|---|---|---|
| mean `|action|`, abduction | 0.556 | 0.502 | 0.454 |
| mean `|action|`, distal `pip` | 0.414 | 0.420 | 0.462 |
| abduction / pip ratio | 1.34 | 1.20 | 0.98 |

Doubling the stiffness moved the ratio from 1.34 to 1.20 — a fraction of the shift that iteration 7's explicit
penalty forced — and the policy still reorients by sweeping. So the sweep strategy is not a workaround for
soft servos. It is what this morphology does with this object: a 4.4 cm cube resting in a cupped palm is
manipulated by the sides of the fingers because that is where the contacts are, and stiffening the joints does
not change where the fingers touch the cube.

Meanwhile every error metric regressed — `orient_rmse` 0.1957 -> 0.2242, `hold_err` 0.1580 -> 0.1989,
`drop_rate` 0.0225 -> 0.0566 — and the seed spread is the widest of any iteration except the baseline
(s.e. 0.0206, seeds ranging over 0.068). Stiffer servos track the commanded offsets more aggressively, so the
same policy output produces harder contacts, which knocks the cube loose more often; the drop rate more than
doubled. `action_slew` fell to 0.1096, but as everywhere else in this experiment that is worth almost nothing
in the composite.

This closes the last lever with a mechanism story, and it closes it informatively rather than ambiguously: the
contact-authority explanation for the sweep behavior is wrong, and the frozen `HAND_KP = 3.0` is not what is
limiting this task.

**What the video shows.** `videos/iter_16_discard.mp4`. The stiffness is visible — the fingers hold their
commanded shapes crisply instead of complying around the cube, and the hand looks more mechanical, less
adaptive. The cube is pushed more forcefully and correspondingly less well controlled: it is knocked out of
square repeatedly, rides up onto the finger edges, and at several goal transitions is visibly bounced rather
than turned. The sweeping motion itself is unchanged from the incumbent, just harder.

**Status.** `discard`. Iteration 5 remains the confirmed best; `best_model/` unchanged; `model.py` reset to
the iteration-5 state, restoring `HAND_KP = prepare.HAND_KP` (`303a70e`).

**Feedback / next.** The user closed the experiment here.

---

## Closing summary

**Final model: iteration 5** (`c15bd53`). Three changes to `model.py` relative to the baseline; `train.py`
untouched:

1. `reorient_reach` L1 penalty enabled at `-2.0`;
2. `keep_held` weight `0.5 -> 1.5`;
3. `history_length = 3` on `yaw_err` and `cube_ang_vel` (actor observation `63 -> 71`).

| metric | baseline (iter 0) | final (iter 5) | change |
|---|---|---|---|
| `reorient_score` (3-seed mean) | 0.311981 +/- 0.025353 | **0.257361 +/- 0.004000** | **-17.5%** |
| `orient_rmse` | 0.219161 | 0.195713 | -10.7% |
| `hold_err` | 0.189334 | 0.158003 | -16.5% (~11 deg -> ~9 deg) |
| `drop_rate` | 0.062174 | 0.022461 | -63.9% |
| `success_rate` | 0.780925 | 0.836426 | +7.1% |
| `settle_time` | 0.121388 | 0.113558 | -6.4% |
| `action_slew` | 0.102151 | 0.130622 | +27.9% (worse; cheap at `SMOOTH_LAMBDA = 0.3`) |

Held-out test on the seed-A checkpoint: `test_orient_rmse = 0.204830`, `reorient_score = 0.269600`,
`drop_rate = 0.024414`, `success = 0.815674` — within ~1% of that checkpoint's validation numbers on every
metric, so the result generalizes rather than being fitted to the validation seed.

**Sixteen iterations, one keep.** After iteration 5 there were eleven consecutive non-improvements. The
useful part of that is that several were explicit two-sided brackets rather than one-directional failures:
`keep_held` was tested at 1.0 (iter 8), 1.5 (incumbent) and 2.0 (iter 15); the reorient kernel at 0.12
(iter 4), 0.25 (incumbent) and 0.35 (iter 9); observation history at 3 (incumbent) and 5 (iter 6). In each
case the incumbent's value was better than both neighbours, so these are demonstrated local optima of those
terms and not merely unbeaten guesses.

**What was learned about the task, beyond the numbers.**

- The policy reorients by *sweeping* the cube sideways with the flanks of the fingers (abduction joints carry
  the action magnitude), not by rolling it with the fingertips. Two separate attempts to change this failed:
  penalizing abduction directly (iter 7) shifted the abduction/flexion ratio from 1.34 to 0.98 and made the
  policy worse at both turning and holding; doubling the servo stiffness (iter 16) barely moved the ratio
  (1.34 -> 1.20) and also made things worse. The sweep is a property of the morphology and the object, not a
  reward exploit and not a symptom of soft servos.
- Drops and orientation error move *together*, not against each other. Every attempt to trade one for the
  other lost on both (iters 8, 15). A cube that is slipping is simultaneously harder to keep and harder to aim.
- Temporal information was the single most valuable thing added, and its benefit arrived mostly through
  *containment* rather than aiming: the 3-step history cut the drop rate from 0.045 to 0.022, more than the
  anti-drop reward term itself achieved.
- Smoothness is close to worthless in this metric. `action_slew` was driven as low as 0.075 (iter 3) and 0.108
  (iter 15) and never paid for the accuracy it cost, because `SMOOTH_LAMBDA = 0.3` makes it a 0.03-scale term
  against a 0.20-scale orientation term.
- The learning setup is bracketed by the frozen compute budget on both sides: lower `learning_rate` (iter 11)
  and a larger network (iter 12) both under-train within 400 iterations, while more PPO epochs (iter 13)
  over-fits each on-policy batch. Two of these are therefore *unmeasurable* here rather than genuinely
  negative.
- Reward shape and learning setup are **not independent** in this system. Iteration 14 paired two changes that
  had each cost about `+0.03` alone and measured an interaction of `-0.023`, with the seed that had collapsed
  in *both* solo runs becoming the best of the three. One-change-at-a-time therefore systematically
  understates what a matched pair can do — a real limitation of the protocol, visible only because both solo
  measurements existed to compare against.

**Comparison with `exp02`, and an honest post-mortem.**

A previous experiment on this task (`orca_inhand_tuning/exp02`) reached `reorient_score = 0.193033`, against
this run's `0.257361`. Both started from the same baseline (`exp02` measured it at 0.310069, this run at
0.311981 — the same controller to within the noise), so the gap is entirely in the search path taken.

Three concrete differences, in rough order of importance:

1. **`exp02` never enabled the L1 `reorient_reach` term; this run built everything on it.** `exp02` tried it
   at `-4` and `-0.5`, discarded both, and moved on. Here it was enabled at `-2.0` in iteration 1 (a tie), kept
   through iteration 2, and then baked into every subsequent candidate including the iteration-5 keep. The L1
   term buys accuracy and costs drops, so `exp02` spent its budget on the anti-drop side instead, and its
   final `drop_rate` was `0.0059` against this run's `0.0225` — a `-0.017` advantage in the composite from
   that term alone.
2. **`exp02` ratcheted `keep_held` in small steps and this run did not.** Its path was
   `0.5 -> 0.7 -> 1.0 -> 1.3 -> 1.45`, four separate keeps, each clearing its own noise band. This run jumped
   `0.5 -> 1.5` in one move (iteration 2) and thereafter only probed 1.0 and 2.0, both of which straddle the
   optimum too widely to reveal that ~1.45 might be better than 1.5.
3. **The smoothness direction was closed off here on the basis of a confounded run.** `exp02`'s single largest
   late gain was `action_rate -0.05 -> -0.1`, worth about `-0.05`. In this run, iteration 3 tested
   `action_rate -0.20` *paired* with `init_std 0.3`, got a clear discard, and I generalized from it that
   "trading accuracy for smoothness is structurally a bad deal at `SMOOTH_LAMBDA = 0.3`". That conclusion was
   drawn from a single over-large, two-variable step, and it was wrong: the intermediate value `-0.1` was
   never tested, and it is precisely where `exp02` found its best result. That over-generalization steered the
   remainder of this search away from a productive direction.

There is also a structural effect worth recording, because it is not anyone's mistake. Iteration 5 was an
unusually *reproducible* result (`s.e. = 0.0040`, the tightest in the experiment), and under the three-seed
rule the incumbent's `sem` sets the keep threshold. A tight `sem_best` is a stricter gate: every later
candidate had to beat `0.2534`, a `+/-0.004` band, whereas `exp02`'s incumbents typically carried `sem` of
`0.010-0.028` and so could ratchet forward on gains of `0.01-0.02`. Iteration 2 illustrates the same effect
from the other side: it beat the baseline on all six sub-metrics and missed a `keep` by `0.0026`. This run's
low-variance keep partly locked its own search.

**Where the remaining headroom probably is**, for a future experiment: start from this run's iteration-2
configuration *without* the L1 term, ratchet `keep_held` upward in small steps as `exp02` did, and test
`action_rate` at `-0.1` on its own. The 3-step observation history from iteration 5 is worth carrying over
regardless — it is the one change here that produced a large, clean, reproducible gain (`-0.032` against
iteration 2, driven mainly by halving the drop rate), and `exp02` never tested it.

**Artifacts.** `best_model/` holds the iteration-5 seed-A checkpoint (`model.pt`), its card
(`MODEL_CARD.md`) and its video (`policy.mp4`). `videos/` holds all seventeen per-iteration videos in order,
`results.tsv` the full table, and this journal the reasoning.
