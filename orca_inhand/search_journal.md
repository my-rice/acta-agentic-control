# Search Journal — Orcahand In-Hand Reorientation (autonomous)

**Run tag:** `exp01` — branch `orca_inhand_auto/exp01`
**Seeds (from `prepare.py`):** A = `prepare.SEED` = **3742**, B = `prepare.CONFIRM_SEEDS[0]` = **101**, C = `prepare.CONFIRM_SEEDS[1]` = **202**.
**Selection metric:** `val_reorient_score = val_orient_rmse + 1.0 * val_drop_rate + 0.3 * val_action_slew` (minimize), 3-seed mean, decided against the incumbent with the `keep` / `tie` / `discard` rule of PROGRAM.md §1.
**Budget:** 21 iterations (0..20), three training runs each.

> **Rendering note (machine constraint, not a protocol change).** `MUJOCO_GL=egl` cannot
> initialise on this host: PyOpenGL 3.1.10 finds `libEGL.so.1` but there is no
> `libGL.so`/`libOpenGL.so` installed, so `mujoco.egl` fails at import. All videos are
> therefore rendered with `MUJOCO_GL=osmesa` (software rasteriser), which works. Framing,
> seed (`EVAL_SEED`) and episode count are untouched, so the videos stay comparable.
> `record_video.py`'s contact sheet needs `ffprobe`, which is not installed either; the
> 5x3 sheet is rebuilt by hand with `ffmpeg` at `checkpoints/video_grid.png`.

---

## Iteration 0 — baseline (status: `baseline`, and the incumbent best)

**What was changed.** Nothing. `model.py` and `train.py` are exactly as the branch starts
(commit `e00ba38`), so every later candidate has a clean reference.

**What happened.** Three runs, one per seed, one at a time.

| seed | `val_reorient_score` |
|---|---|
| A = 3742 | 0.308984 |
| B = 101 | 0.313511 |
| C = 202 | 0.329547 |

**mean = 0.317347 +/- 0.006238 (s.e.)**. Sub-metrics (3-seed means):
`orient_rmse` 0.214490 rad, `hold_err` 0.181710 rad, `drop_rate` 0.073568,
`success_rate` 0.809082, `settle_time` 0.113159 s, `action_slew` 0.097632 (~2.44 rad/s).

The seed spread is small (s.e. 0.0062, ~2% of the mean), so the noise floor for this
protocol is about +/-0.006 — a candidate has to beat 0.3111 to count as a `keep`.

**Where the score comes from.** `orient_rmse` is 0.2145 of the 0.3173 total (68%),
`drop_rate` contributes 0.0736 (23%) and `0.3 * action_slew` only 0.0293 (9%). The
reorientation error is the bottleneck by a wide margin.

**Behaviour (from the video).** `videos/iter_00_baseline.mp4` (and this is also the
current best policy's video, `best_model/policy.mp4`, since the baseline is the
incumbent). The hand keeps the cube cradled in the palm for both rendered episodes —
no drop, no squeeze-out. The green (target) and orange (current) yaw arrows sit almost
on top of each other for most of each goal window, and visibly separate only in the few
frames right after a goal switch, which matches the very short `settle_time` (0.11 s).
What the video does *not* show is any decisive, large in-hand rotation: the fingers
shuffle and re-seat around the cube, nudging it a few degrees at a time, and the cube's
yaw ends up "close enough" rather than on target. That is the signature of the numbers:
error crosses the 0.15 rad success threshold quickly, then stalls at an RMS of ~0.18 rad
(~10 deg) instead of converging to zero.

**Next change and why.** The bottleneck is the residual steady-state error, not the
speed of the response and not smoothness. `hold_err` (0.182) is nearly as large as
`orient_rmse` (0.214), so most of the cost is accumulated *while holding*, after the
policy has already got close. The only shaping pressure on that error is the Gaussian
kernel `exp(-e^2/std^2)` with `std=0.25`, whose gradient goes to zero as `e -> 0`: once
the cube is within ~10 deg there is almost nothing left pulling it in, and the residual
error is cheaper to tolerate than to fix. Iteration 1 therefore enables the
`reorient_reach` L1 term with weight **-2.0** (the lever the protocol leaves inactive at
0.0). L1 has a constant-magnitude gradient at every distance, including arbitrarily close
to zero, so it should keep pulling the cube onto the target through the hold windows.
Expected effect: `hold_err` and hence `orient_rmse` fall; the risk is a more aggressive
policy that squeezes or spins the cube out of the hand, which would show up as a higher
`drop_rate` and/or `action_slew`, so both are watched.

---

## Iteration 1 — enable the L1 `reorient_reach` penalty at -2.0 (status: `discard`)

**What was changed.** In `model.py`, the `reorient_reach` reward term (the L1 folded-yaw
penalty, `|e|`) was switched on from weight `0.0` to **`-2.0`**. Commit `b6350d9`. One
change, nothing else touched.

**Why.** Iteration 0 showed the cost is dominated by residual orientation error
(`orient_rmse` 0.2145 of a 0.3173 total) and that the error persists through the hold
windows (`hold_err` 0.182). The only term shaping that error was the Gaussian kernel,
whose gradient vanishes as the error goes to zero, so the last ~10 deg had almost no
pressure on it. L1 has a constant-magnitude gradient everywhere, so the expectation was a
lower `hold_err` and hence a lower `orient_rmse`.

**What happened.**

| seed | `val_reorient_score` | vs baseline |
|---|---|---|
| A = 3742 | 0.342622 | +0.034 |
| B = 101 | 0.352828 | +0.039 |
| C = 202 | 0.290633 | -0.039 |

**mean = 0.328694 +/- 0.019257 (s.e.)** against the incumbent 0.317347 +/- 0.006238.
`0.328694 > 0.317347 + 0.006238`, so this is a **discard**.

The sub-metrics say why, and they are consistent across seeds even though the composite
is not: `action_slew` rose from 0.097632 to **0.123412** (+26%), `hold_err` from 0.181710
to 0.189339, and `success_rate` fell from 0.809 to 0.784. `orient_rmse` was flat
(0.215173 vs 0.214490) — the term bought *no* accuracy at all and paid for it in
smoothness. The seed spread also tripled (s.e. 0.0193 vs 0.0062), i.e. the constant-
gradient penalty makes training less stable, not just worse on average.

**What the video shows.** `videos/iter_01_discard.mp4` versus the incumbent
`best_model/policy.mp4`. The difference is obvious in the contact sheet: where the
baseline keeps all four fingers curled around the cube and re-seats them in small
increments, this policy repeatedly flings the index and middle fingers wide open, away
from the cube, and then slaps them back. In several frames the cube is visibly tilted
rather than sitting flat on the palm. It is pawing at the cube instead of cradling and
turning it. That is exactly the +26% `action_slew`, and it explains the worse drops on
seeds A and B: a constant penalty on `|e|` at every step makes *any* motion that might
reduce the error worth attempting, including motions that break the grasp.

**Decision.** `discard`. The repository is reset to the baseline commit before the next
candidate; the incumbent best remains iteration 0 at 0.317347 +/- 0.006238.

**Next change and why.** The lesson is that the far-field error and the near-field error
want *different* shaping, and a single constant-gradient penalty applied to both makes
the policy reckless. Looking again at where the error lives: `success_rate` is 0.81 while
`orient_rmse` is 0.215 rad — most goals *do* land inside the 0.15 rad threshold, so the
RMS is dominated by a minority of hard goals that need a large rotation and never get
there. With `std = 0.25`, a 0.6 rad error earns `exp(-5.8) ~ 0.003`: the reward is flat
out there, so the policy has no incentive to attempt the big rotations at all, and it is
optimal to sit still and collect `keep_held`. Iteration 2 therefore reshapes the
reorientation kernel itself into a **two-scale (coarse + fine) Gaussian**:
`0.5 * exp(-e^2/0.45^2) + 0.5 * exp(-e^2/0.10^2)`, same total weight 1.0 and the same
maximum of 1.0 at zero error. The coarse lobe gives a real, bounded gradient out at
0.4-0.8 rad where the current kernel is flat, so the hard goals become worth attempting;
the fine lobe puts a sharp peak inside the success threshold so precision still pays.
Unlike L1 the reward stays bounded and its gradient still fades at the extremes, which
should avoid the flailing seen here. Expected effect: `orient_rmse` and `settle_time`
fall on the hard goals, `success_rate` rises; watch `drop_rate` and `action_slew` for the
same recklessness this iteration showed.

---

## Iteration 2 — two-scale (coarse + fine) reorientation kernel (status: `keep` — NEW BEST)

**What was changed.** In `model.py`, `reorient_reward` only. The single Gaussian
`exp(-e^2/0.25^2)` became `0.5*exp(-e^2/0.45^2) + 0.5*exp(-e^2/0.10^2)`, keeping the term
weight at 1.0 and the maximum at 1.0. Commit `e85af7d`.

**Why.** Iteration 1 established that the far-field and the near-field error need
different shaping and that a constant-gradient penalty on both makes the policy reckless.
With `std=0.25` a 0.6 rad error is worth `exp(-5.8) ~ 0.003`, so the hard goals — the
minority that dominate the RMS, since `success_rate` was already 0.81 — were simply not
worth attempting. The coarse lobe restores a bounded gradient out at 0.4-0.8 rad; the fine
lobe puts a sharp peak inside the 0.15 rad success threshold so precision still pays.

**What happened.**

| seed | `val_reorient_score` | vs baseline seed |
|---|---|---|
| A = 3742 | 0.283030 | -0.026 |
| B = 101 | 0.270088 | -0.043 |
| C = 202 | 0.322486 | -0.007 |

**mean = 0.291868 +/- 0.015758 (s.e.)** against the incumbent 0.317347 +/- 0.006238.
`0.291868 < 0.317347 - 0.006238`, so this is a **keep** and the new best.

Every sub-metric moved the right way at once, which is what makes this convincing rather
than lucky: `orient_rmse` 0.214490 -> 0.207377, `hold_err` 0.181710 -> 0.171063,
`drop_rate` 0.073568 -> 0.057943, `success_rate` 0.809 -> 0.837, and `action_slew`
0.097632 -> 0.088493. The improvement is *not* bought with aggression — unlike iteration
1, this policy is both more accurate and smoother. All three seeds improved; seed C
improved least (0.322486) and is what inflates the s.e. to 0.0158.

**What the video shows.** `videos/iter_02_keep.mp4`, which is also the new
`best_model/policy.mp4`. Against the baseline sheet the grasp is visibly better
organised: the cube sits flat and centred in the palm instead of riding up on one edge,
the thumb stays planted on the far face through the whole episode, and the four fingers
stay curled on the near side, walking the cube around rather than releasing and
re-grabbing. The orange (current) and green (target) arrows overlap in almost every
sampled frame; they separate only in the frames immediately after a goal switch. That
matches the numbers — the same fast settle as before, but a tighter hold and far fewer
excursions that could dump the cube.

**Next change and why.** `orient_rmse` is still 71% of the score (0.2074 of 0.2919), with
`drop_rate` 20% and `0.3*action_slew` 9%, so orientation error remains the target. The
kernel change helped by making the far field *worth* something, but the reward is still
purely a function of the instantaneous state: it says where the cube should be, never
whether the policy is currently making progress toward it. On the hard goals the video
still shows the cube being nudged in small increments with pauses in between. Iteration 3
therefore adds a **progress (potential-shaping) term**: `-sign(e) * omega_z` (the cube's
yaw rate signed so that turning toward the target is positive), clamped to +/-2 rad/s and
weighted 0.1. Because it is the time derivative of `-|e|`, its sum over a goal window
telescopes to `|e_start| - |e_end|`: it cannot be farmed by spinning or oscillating, it
only pays for net progress. Expected effect: faster, more committed rotations on the
large-error goals, so `orient_rmse` and `settle_time` fall. Watch `drop_rate` and
`action_slew` — a term that rewards turning speed is exactly the kind that can tip back
into the iteration-1 flailing, and if it does, the answer is a smaller weight rather than
the term itself being wrong.

---

## Iteration 3 — `reorient_progress` potential-shaping term at 0.1 (status: `discard`)

**What was changed.** In `model.py`, a new reward term `reorient_progress` =
`clamp(-sign(e) * omega_z, -2, +2)` (the cube's yaw rate, signed so that turning toward
the target is positive) added at weight **0.1**, on top of the iteration-2 best. Commit
`12ff616`.

**Why.** After iteration 2 the reward was still a pure function of the instantaneous
state: it says where the cube should be but never whether the policy is making progress.
Because this term is the time derivative of `-|e|`, its sum over a goal window telescopes
to `|e_start| - |e_end|`, so it pays only for net progress and cannot be farmed by
spinning or oscillating — the property that made it worth trying where the L1 penalty of
iteration 1 had failed.

**What happened.**

| seed | `val_reorient_score` | vs iter-2 best, same seed |
|---|---|---|
| A = 3742 | 0.322587 | +0.040 |
| B = 101 | 0.269200 | -0.001 |
| C = 202 | 0.331178 | +0.009 |

**mean = 0.307655 +/- 0.019387 (s.e.)** against the incumbent 0.291868 +/- 0.015758.
The `discard` threshold is `0.291868 + 0.015758 = 0.307626`, and the candidate came in at
`0.307655` — over it by 0.00003. By the rule as written this is a **discard**, but it is
worth recording honestly that it sits within a rounding error of the `tie` band; the
practical conclusion is the same either way (the incumbent stands, and nothing is built on
this state), but the term should not be read as clearly harmful, only as *not helping*.

The sub-metrics say where it went: `orient_rmse` was flat (0.207575 vs 0.207377) and
`hold_err` flat (0.172511 vs 0.171063) — the progress term bought no accuracy at all —
while `drop_rate` rose from 0.057943 to 0.071615 and `action_slew` from 0.088493 to
0.094884. Seed A carried almost all of the damage (`drop_rate` 0.080 there).

**What the video shows.** `videos/iter_03_discard.mp4` against `best_model/policy.mp4`
(iteration 2). The regression is the same family as iteration 1, milder: the fingers
splay wider and sit lower, several frames catch the cube tilted up on an edge rather than
flat on the palm, and the tidy thumb-plus-curled-fingers cradle of iteration 2 is less
consistent. Rewarding turning *speed*, even in a non-farmable form, buys speed the policy
already had and costs grasp security it needed.

**Decision.** `discard`. Reset to the iteration-2 commit; the best remains
0.291868 +/- 0.015758.

**Next change and why.** Two independent attempts (iterations 1 and 3) to push harder on
the *motion* have now both failed the same way — more drops and more slew for no accuracy
— while the one change that reshaped *what the policy is told to aim at* (iteration 2)
improved every sub-metric at once. That is evidence the limit is not the incentive to turn
but the policy's ability to judge its own grasp: the observation set is a single instant
of joint state and cube pose, with no contact information at all, so whether a finger is
actually loaded, whether the cube is slipping, and whether the last action helped are all
invisible. This is a partially observed problem being handled with a memoryless policy.
Iteration 4 therefore gives both actor and critic an **observation history of 3 steps**
(`history_length=3` on the observation groups, flattened), which is the standard remedy:
slip and contact state are not observable at one instant but their signature is in the
recent trajectory. `mjlab`'s observation manager supports this directly, so it costs
nothing but observation width (~62 -> ~186 inputs into the existing (512, 256, 128) net).
Expected effect: better grasp regulation, so `drop_rate` falls, and steadier holds, so
`hold_err` and `orient_rmse` fall; the risk is simply that the wider input slows learning
within the fixed 400-iteration budget, which would show up as everything getting slightly
worse together.

---

## Iteration 4 — 3-step observation history for actor and critic (status: `discard`)

**What was changed.** In `model.py`, `history_length=3` on both observation groups, so the
policy and value function see the last three observation vectors (63 -> 189 inputs)
instead of one. Commit `0e704ed`, on top of the iteration-2 best.

**Why.** Iterations 1 and 3 both tried to make the policy *turn harder* and both failed
the same way (more drops, more slew, no accuracy), while the one success reshaped what the
policy aims at. The hypothesis was that the limit is what the policy can perceive: with a
single instant of joint state and cube pose and no contact sensing at all, whether a finger
is loaded, whether the cube is slipping, and whether the last action helped are simply not
in the observation. A short history is the standard remedy for that partial observability.

**What happened.**

| seed | `val_reorient_score` | vs iter-2 best, same seed |
|---|---|---|
| A = 3742 | 0.366673 | +0.084 |
| B = 101 | 0.345592 | +0.076 |
| C = 202 | 0.330587 | +0.008 |

**mean = 0.347617 +/- 0.010466 (s.e.)** against the incumbent 0.291868 +/- 0.015758 — far
above the discard threshold, so a clear **discard**, and the worst result of the campaign
so far. It is worse than the *baseline*, not just worse than the incumbent.

Unlike iterations 1 and 3, this did not trade one sub-metric for another: everything got
worse together — `orient_rmse` 0.207 -> 0.230, `hold_err` 0.171 -> 0.202, `drop_rate`
0.058 -> 0.088, `success_rate` 0.837 -> 0.769, `settle_time` 0.111 -> 0.128,
`action_slew` 0.088 -> 0.099 — with a *small* seed spread (s.e. 0.0105). A uniform,
reproducible degradation across every measure is the signature of an undertrained policy,
not of a bad objective: tripling the input width inside a frozen 400-iteration budget
costs more in sample efficiency than the extra information is worth.

**What the video shows.** `videos/iter_04_discard.mp4`. The grasp is visibly *loose*: the
fingers lie extended and flat, barely wrapped around the cube in most frames, and in
several the cube is riding up tilted on one edge instead of sitting flat in the palm. It
looks like a policy that has not finished learning to hold, which is exactly what the
uniform regression says.

**A note on the renderer.** With `history_length` set, `record_video.py` crashes inside
mjlab's history `CircularBuffer` (`torch.where(..., out=...)` refuses tensors that require
grad, and `view_policy.render_video` rolls out without `torch.no_grad()`). Both files are
frozen, so this video was produced by a scratchpad wrapper that calls the same
`view_policy.render_video` with the same checkpoint, output path, framing, `EVAL_SEED` and
2 episodes, inside `torch.no_grad()`. Nothing in the repository was modified, and the video
is comparable with every other one. This only affects history-based controllers.

**Decision.** `discard`. Reset to the iteration-2 commit; the best remains
0.291868 +/- 0.015758.

**Next change and why.** Four iterations in, the pattern is consistent: this task is
**budget-limited**, not information-limited or incentive-limited. Every change that made
the learning problem harder (a constant-gradient penalty, a velocity term, a 3x wider
observation) cost more than it returned, and the only change that helped made the existing
objective easier to follow. The learning setup itself has not been touched at all, and it
is where a budget-limited run has the most to gain. Iteration 5 therefore doubles the
number of PPO minibatches, `num_mini_batches` **4 -> 8** in `train.py`: with 2048 envs x 32
steps = 65536 samples per collection and 5 epochs, that is 40 gradient updates per
collection instead of 20, i.e. twice the optimisation per unit of simulation, which is
exactly the currency that is scarce here. The adaptive-KL schedule already guards the step
size, so the extra updates should be absorbed rather than destabilising. Expected effect:
the same policy family reaching a better point inside the same 400 iterations — every
sub-metric improving slightly, as in iteration 2, rather than one trading against another.

---

## Iteration 5 — PPO `num_mini_batches` 4 -> 8 (status: `keep` — NEW BEST)

**What was changed.** In `train.py`, `num_mini_batches` from 4 to 8. Nothing else; the
controller is exactly the iteration-2 best. Commit `a4d41c7`.

**Why.** The first four iterations produced a consistent diagnosis: this run is
**budget-limited**. Every change that made the learning problem harder (iteration 1's
constant-gradient penalty, iteration 3's velocity term, iteration 4's 3x wider
observation) cost more than it returned, and iteration 4's uniform, low-variance
degradation was the signature of a policy that simply had not finished learning. With
2048 envs x 32 steps = 65536 samples per collection and 5 epochs, 4 minibatches means only
20 gradient updates per collection. Doubling the minibatch count doubles that to 40 — twice
the optimisation per unit of simulation, which is the scarce resource here — while the
adaptive-KL schedule still guards the step size.

**What happened.**

| seed | `val_reorient_score` | vs iter-2 best, same seed |
|---|---|---|
| A = 3742 | 0.238996 | -0.044 |
| B = 101 | 0.274481 | +0.004 |
| C = 202 | 0.311800 | -0.011 |

**mean = 0.275092 +/- 0.021019 (s.e.)** against the incumbent 0.291868 +/- 0.015758. The
keep threshold is `0.291868 - 0.015758 = 0.276110`, and the candidate came in at 0.275092
— a **keep**, but by only 0.001, so this is a marginal one and worth stating plainly.

What makes it credible beyond the composite is that every sub-metric moved the right way
again, and by more than the composite suggests: `orient_rmse` 0.207377 -> 0.193693,
`hold_err` 0.171063 -> 0.154236 (a 10% cut in the steady-state error), `success_rate`
0.837 -> 0.859, `settle_time` 0.111 -> 0.102, `action_slew` 0.088 -> 0.084, `drop_rate`
essentially unchanged at 0.056. Seed A is now 0.2390, the best single run of the campaign.
Seed C remains the stubborn one (0.3118) and is what keeps the s.e. large.

**What the video shows.** `videos/iter_05_keep.mp4`, also the new `best_model/policy.mp4`.
This is the first video where the hand looks like it is *manipulating* rather than
*holding*: the fingers stay wrapped around the cube's near face with the thumb planted on
top, and several frames catch the cube part-way through a rotation, turned onto a corner
toward the camera while still fully seated in the palm. The target and current arrows are
distinguishable in more frames than before — the policy is making larger, more deliberate
corrections rather than nudging — yet the cube never rides up or tilts out, which is why
`drop_rate` held flat while the error fell.

**Next change and why.** The bottleneck ordering is unchanged — `orient_rmse` 0.194 is 70%
of the 0.275 score, `drop_rate` 0.056 is 20%, `0.3*action_slew` 0.025 is 9% — but the
lesson of this iteration is that the cheapest way to reduce it is more optimisation per
sample, not a cleverer objective. That lever is not exhausted: 40 updates per collection
is still modest for 65536 samples. Iteration 6 therefore raises
`num_learning_epochs` **5 -> 8** in `train.py`, taking the updates per collection from 40
to 64, the same currency by a different route (re-using each sample more times rather than
splitting it more finely). Expected effect: the same broad improvement across sub-metrics.
The risk is the opposite of iteration 4's — too many passes over the same batch can
overfit the collection and destabilise the policy — and it would show as a *rise* in
`action_slew` and in the seed spread, so both are the things to watch.

---

## Iteration 6 — PPO `num_learning_epochs` 5 -> 8 (status: `discard`)

**What was changed.** In `train.py`, `num_learning_epochs` from 5 to 8, on top of the
iteration-5 best (which keeps `num_mini_batches=8`). Updates per collection go from 40 to
64. Commit `e89fa34`.

**Why.** Iteration 5 showed that more optimisation per unit of simulation is the most
valuable thing to buy in a budget-limited run. Raising the epoch count is the other route
to the same currency: re-use each collected sample more times instead of splitting it more
finely.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.326792 | +0.088 |
| B = 101 | 0.274999 | +0.001 |
| C = 202 | 0.340355 | +0.029 |

**mean = 0.314049 +/- 0.019914 (s.e.)** against the incumbent 0.275092 +/- 0.021019.
The discard threshold is 0.296111, so this is a clear **discard** — it gives back the whole
of iterations 2 and 5 and lands near the original baseline.

The two routes to "more updates" are therefore *not* equivalent, which is the real finding
here. Splitting the same data into more minibatches helped (iteration 5); passing over the
same data more times hurt. Every sub-metric regressed to roughly baseline levels —
`orient_rmse` 0.194 -> 0.214, `hold_err` 0.154 -> 0.186, `drop_rate` 0.056 -> 0.073,
`success_rate` 0.859 -> 0.807 — while `action_slew` stayed low (0.084 -> 0.089). That
combination, worse tracking without extra chatter, is what over-fitting a collection looks
like: the policy is being pulled repeatedly toward a stale advantage estimate, and the
adaptive-KL controller responds by shrinking the learning rate, so it ends up moving less
per collection, not more.

**What the video shows.** `videos/iter_06_discard.mp4`. The deliberate mid-rotation poses
that appeared in iteration 5 are gone: the fingers lie flatter and less wrapped, and the
cube sits passively in the palm through most of the sampled frames. It has reverted to the
holding-rather-than-manipulating behaviour of the early iterations.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** Iterations 5 and 6 isolate a clean distinction: *finer splitting*
of a collection is worth having, *more passes* over it is not. The finer-splitting lever
has only been moved one notch (4 -> 8) and the winning direction is known, so iteration 7
takes it one further notch: `num_mini_batches` **8 -> 16** in `train.py`, i.e. 80 updates
per collection on minibatches of 4096, still 5 epochs. This directly tests whether
iteration 5's gain was the first step of a trend or a one-off sweet spot, which is worth
knowing before spending the remaining budget on reward shaping. Expected effect, if the
trend holds: another broad improvement, most visibly in `hold_err` and `orient_rmse`. If
instead the minibatches become too small to give a stable gradient, it will look like
iteration 6 — worse tracking with a shrinking effective step — and that answers the
question just as usefully, at which point the search moves back to the reward, where the
fine lobe of the kernel (`std_fine=0.10`) now sits right at the `hold_err` of 0.154 and is
the obvious next target.

---

## Iteration 7 — PPO `num_mini_batches` 8 -> 16 (status: `tie`)

**What was changed.** In `train.py`, `num_mini_batches` from 8 to 16 (80 updates per
collection on minibatches of 4096), on top of the iteration-5 best. Commit `233678e`.

**Why.** Iterations 5 and 6 isolated the direction that works — finer splitting of a
collection, not more passes over it — and that lever had only been moved one notch. This
tested whether the iteration-5 gain was the first step of a trend or a sweet spot.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.287227 | +0.048 |
| B = 101 | 0.249879 | -0.025 |
| C = 202 | 0.310790 | -0.001 |

**mean = 0.282632 +/- 0.017733 (s.e.)** against the incumbent 0.275092 +/- 0.021019. The
difference (0.0075) is well inside the incumbent's s.e. of 0.021, so this is a **`tie`**:
the protocol cannot resolve it, the incumbent stands, and nothing is built on this state.
The answer to the question is therefore "sweet spot, not trend" — 8 minibatches is as far
as this lever goes.

The sub-metrics are the interesting part, because the tie hides a genuine change of
behaviour rather than a null result. This policy is markedly *more conservative* than the
incumbent: `drop_rate` fell to **0.046** and `action_slew` to **0.072**, both the best
values of the campaign, while `orient_rmse` rose 0.194 -> 0.214 and `hold_err` 0.154 ->
0.182 and `success_rate` fell 0.859 -> 0.808. It bought stability and smoothness with
accuracy, at almost exactly the metric's exchange rate — which is why the composite came
out level.

**What the video shows.** `videos/iter_07_tie.mp4` against `best_model/policy.mp4`. The
difference is easy to see: here the fingers lie spread and flat, pressing the cube down
into the palm, and the cube barely moves through most of the sampled frames. The
incumbent's deliberate mid-rotation poses are absent. This is a policy that has learned to
clamp rather than to turn — very safe, not very accurate.

**Decision.** `tie`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** The PPO lever is done, so the search returns to the reward, and
iteration 7 has just shown where the trade-off lives: the metric is nearly indifferent
between clamping and turning, so a shaping change that makes *accuracy* pay more should
break the tie in the useful direction. Looking at where the incumbent's error actually
sits: `hold_err` is 0.154 rad, and the fine lobe of the kernel has `std_fine = 0.10`, so at
the current operating point it contributes `exp(-0.154^2/0.10^2) = 0.093` — almost nothing.
The reward the policy experiences while holding is dominated by the coarse lobe, which is
flat there (0.89 of its maximum). In other words the kernel that won iteration 2 is now
saturated at the wrong end: the policy is sitting in the flat region of the coarse lobe and
never feels the fine one. Iteration 8 therefore shifts the mix toward precision —
`0.35 * exp(-e^2/0.45^2) + 0.65 * exp(-e^2/0.10^2)`, the same two scales and the same
maximum of 1.0, but 30% more of the fixed reward mass placed where the last 10 degrees are
decided. Expected effect: `hold_err` and hence `orient_rmse` fall; the risk is that
reducing the coarse lobe weakens the far-field pull that made iteration 2 work, which would
show up as a *worse* `settle_time` and a lower `success_rate` on the hard goals.

---

## Iteration 8 — reorientation kernel mix 0.35 coarse / 0.65 fine (status: `discard`)

**What was changed.** In `model.py`, the two-scale kernel's mix from `0.5/0.5` to
`0.35 * exp(-e^2/0.45^2) + 0.65 * exp(-e^2/0.10^2)` — same two scales, same maximum of
1.0, 30% more of the reward mass on the fine lobe. Commit `ca99cfc`.

**Why.** At the incumbent's operating point (`hold_err` 0.154 rad) the fine lobe
contributes `exp(-0.154^2/0.10^2) = 0.09` and the coarse lobe sits at 0.89 of its maximum,
i.e. flat. The policy therefore spends the hold windows in a region where almost nothing
rewards getting closer, and iteration 7 had just shown the metric to be nearly indifferent
between clamping and turning. Moving mass onto the fine lobe was meant to make the last
10 degrees pay.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.314566 | +0.076 |
| B = 101 | 0.317706 | +0.043 |
| C = 202 | 0.309916 | -0.002 |

**mean = 0.314063 +/- 0.002263 (s.e.)** against the incumbent 0.275092 +/- 0.021019 — far
past the discard threshold, so a clear **discard**. The s.e. of 0.0023 is the smallest of
the campaign: all three seeds landed within 0.008 of each other, so this is a thoroughly
reproducible regression, not seed noise.

`orient_rmse` rose 0.194 -> 0.220, `hold_err` 0.154 -> 0.188, `drop_rate` 0.056 -> 0.066,
`success_rate` 0.859 -> 0.801, `action_slew` 0.084 -> 0.094. Precision got *worse*, which
is the opposite of what the change was aimed at, and that is the useful information: the
binding constraint is not the reward for the last 10 degrees, it is the pull that gets the
cube across the first 30. Taking 30% of the mass off the coarse lobe cost far more on the
hard goals than the fine lobe could return on the easy ones — the same lesson as iteration
2, seen from the other side.

**What the video shows.** `videos/iter_08_discard.mp4`. In several frames the cube is
tipped up onto an edge with the fingers underneath it, rather than sitting flat: the policy
is trying to lever the cube into fine alignment and destabilising it in the process. The
raised `drop_rate` and `action_slew` follow directly from that.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** Two points on the mix axis now exist and they define a slope:
`0.5/0.5` scores 0.275 and `0.35/0.65` scores 0.314, so moving mass *toward* the fine lobe
is strongly bad. The natural continuation is the other direction, and iteration 9 takes it:
`0.65 * exp(-e^2/0.45^2) + 0.35 * exp(-e^2/0.10^2)`. This is the same one-parameter axis,
tested on the side the evidence points to, and it is cheap to interpret — if the slope is
monotone, this should improve `orient_rmse` and `success_rate` on the hard goals in the way
iteration 2 first did; if instead it also regresses, then `0.5/0.5` is a genuine optimum on
this axis and the reward's shape is settled, which frees the remaining budget for the
exploration distribution (`init_std`), the one major lever still untouched.

---

## Iteration 9 — reorientation kernel mix 0.65 coarse / 0.35 fine (status: `discard`)

**What was changed.** In `model.py`, the two-scale kernel's mix from `0.5/0.5` to
`0.65 * exp(-e^2/0.45^2) + 0.35 * exp(-e^2/0.10^2)` — the opposite direction from
iteration 8, same scales, same maximum. Commit `a9246ba`.

**Why.** Iteration 8 established a slope on the mix axis (`0.5/0.5` = 0.275,
`0.35/0.65` = 0.314), and the evidence pointed at the coarse lobe as the term that matters.
This tested whether the slope continues — whether even more far-field pull helps — or
whether `0.5/0.5` is an optimum.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.259137 | +0.020 |
| B = 101 | 0.308826 | +0.034 |
| C = 202 | 0.333565 | +0.022 |

**mean = 0.300509 +/- 0.021884 (s.e.)** against the incumbent 0.275092 +/- 0.021019,
past the 0.296111 discard threshold: a **discard**, though a much milder one than iteration
8 (+0.025 rather than +0.039), and all three seeds regressed by a similar amount.

`orient_rmse` 0.194 -> 0.209, `hold_err` 0.154 -> 0.176, `success_rate` 0.859 -> 0.822,
`drop_rate` 0.056 -> 0.066, `action_slew` essentially unchanged at 0.085.

**This settles the reward's shape.** Both directions off `0.5/0.5` are worse, and by
similar margins, so the equal mix is a genuine optimum on this axis rather than an
arbitrary starting point that happened to work — the two lobes are doing complementary
jobs and neither can be traded for the other. Together with iterations 1 and 3 (extra
reward terms both harmful) the reward is now as well-characterised as this budget allows,
and further nudges on it would be spending iterations to measure noise.

**What the video shows.** `videos/iter_09_discard.mp4`. The behaviour sits between the
incumbent and iteration 7's clamping policy: the cube stays flat and well seated, the
fingers stay curled around it, but it rotates less decisively than the incumbent and the
arrows stay separated for longer after a switch. Weakening the fine lobe made the endgame
lazy without buying anything on the approach.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** With the reward shape settled and the PPO update budget settled,
the one major lever never touched is the **exploration distribution**. `init_std` is 0.5,
and since actions are joint-offset targets scaled by `HAND_ACTION_SCALE = 0.5 rad`, that is
roughly +/-0.25 rad of noise injected into every one of the 17 joints at every control
step — very large for a task whose whole difficulty is maintaining a delicate cradle while
turning a 4.4 cm cube. That noise does not just make the final policy chattery, it corrupts
the *data*: a large fraction of training rollouts will drop the cube for reasons that have
nothing to do with the policy's mean action, so the advantage estimates are dominated by
exploration accidents. Iteration 10 therefore sets `init_std` **0.5 -> 0.3** in `train.py`.
Expected effect: cleaner training data and a tighter final policy — lower `action_slew`
directly, and lower `orient_rmse` and `drop_rate` indirectly. The risk is under-exploration
(the policy settles into the "clamp and don't turn" optimum that iteration 7 fell into),
which would show as a low `drop_rate` and low `action_slew` alongside a *higher*
`orient_rmse` — a signature this campaign has now seen clearly enough to recognise.

---

## Iteration 10 — exploration `init_std` 0.5 -> 0.3 (status: `discard`)

**What was changed.** In `train.py`, the action distribution's `init_std` from 0.5 to 0.3,
on top of the iteration-5 best. Commit `12d38fd`.

**Why.** Actions are joint-offset targets scaled by `HAND_ACTION_SCALE = 0.5 rad`, so
`init_std = 0.5` injects roughly +/-0.25 rad of noise into each of the 17 joints at every
control step. The hypothesis was that this is large enough to corrupt the training data
itself — many rollouts would drop the cube for reasons unrelated to the policy's mean
action — and that quieter exploration would give cleaner advantage estimates and a tighter
final policy.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.411522 | +0.173 |
| B = 101 | 0.359978 | +0.085 |
| C = 202 | 0.397881 | +0.086 |

**mean = 0.389794 +/- 0.015419 (s.e.)** — by a wide margin the worst result of the
campaign, far worse than the untuned baseline (0.317). An emphatic **discard**, and the
hypothesis was simply wrong.

The sub-metrics show it was *not* the under-exploration failure mode predicted (low drops,
low slew, poor accuracy). `action_slew` did fall as expected (0.084 -> 0.082), but
`drop_rate` more than doubled, 0.056 -> **0.118**, `orient_rmse` rose 0.194 -> 0.247,
`hold_err` 0.154 -> 0.222 and `success_rate` fell 0.859 -> 0.727. A policy that drops the
cube in one episode in eight has not become conservative; it has failed to learn to hold at
all. The large exploration noise was evidently doing useful work: on a contact-rich task,
the wide action distribution is what discovers the finger re-seating motions in the first
place, and the drops it causes during training are informative rather than merely noisy.

**What the video shows.** `videos/iter_10_discard.mp4`. The green target arrow is plainly
separated from the orange current arrow in most of the bottom-row frames — large,
persistent yaw errors that never close — while the fingers sit half-open and the cube
drifts toward the edge of the palm in the final frames. It is neither clamping nor turning:
it is a policy that has not learned the task.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** This was the campaign's clearest single-lever effect (+0.115 for
a 0.2 reduction in `init_std`), which says the *scale* of the policy update is worth
attention even though its direction here was wrong. The budget-limited diagnosis still
holds, and there is one more way to buy learning progress per collected sample that has not
been tried: the size of each policy step. The adaptive schedule currently targets
`desired_kl = 0.01`, and it is the binding constraint on how far the policy may move per
collection — iteration 6's failure was in part the KL controller cutting the learning rate
in response to repeated passes. Iteration 11 therefore sets `desired_kl` **0.01 -> 0.02**
in `train.py`, allowing roughly twice the policy movement per collection while keeping
everything else at the incumbent. This is the same currency that iteration 5 bought
successfully (more progress per unit of simulation), obtained by a third route: not more
updates, not more passes, but larger permitted steps. Expected effect: faster convergence
inside the fixed 400 iterations, so lower `orient_rmse` and `hold_err`. The risk is the
familiar instability signature — rising `action_slew` and a wider seed spread — if the
larger steps overshoot.

---

## Iteration 11 — PPO `desired_kl` 0.01 -> 0.02 (status: `discard`)

**What was changed.** In `train.py`, the adaptive schedule's KL target from 0.01 to 0.02,
on top of the iteration-5 best. Commit `8e90a5b`.

**Why.** The KL target is what bounds how far the policy may move per collection, and it is
the third route to the currency iteration 5 bought successfully: not more updates, not more
passes, but larger permitted steps. In a budget-limited run, allowing roughly twice the
movement per collection should reach a better policy inside the same 400 iterations.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.343709 | +0.105 |
| B = 101 | 0.334299 | +0.060 |
| C = 202 | 0.356873 | +0.045 |

**mean = 0.344960 +/- 0.006547 (s.e.)** — a clear **discard**, worse than the baseline, and
with a small spread, so it is reproducible rather than unlucky.

The failure signature is exactly the one predicted for overshooting: `action_slew` rose
from 0.084 to **0.111** (+33%), the largest slew of any iteration except the L1 experiment,
together with `orient_rmse` 0.194 -> 0.233, `hold_err` 0.154 -> 0.207 and `success_rate`
0.859 -> 0.766. Larger steps do not buy faster convergence here; they buy a noisier policy
that lands somewhere worse.

Taken with iterations 5, 6 and 7 this completes a coherent picture of the learning setup:
of the three ways to spend more optimisation per collected sample, only *finer minibatch
splitting* helps, and only up to 8 minibatches. More passes (iteration 6), more splitting
still (iteration 7), and larger steps (this one) are all neutral-to-harmful. The default
PPO configuration was closer to well-tuned than the budget-limited diagnosis suggested;
its one real deficiency was the update count, and that has been fixed.

**What the video shows.** `videos/iter_11_discard.mp4`. The fingers are noticeably more
splayed and the cube rides higher on the palm, tipping onto an edge in a couple of frames.
The motion looks twitchy rather than deliberate compared with the incumbent — the visual
counterpart of the +33% slew.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** The largest single-lever effect measured in this campaign is the
exploration scale: dropping `init_std` from 0.5 to 0.3 cost +0.115, more than any other
change moved the metric in either direction. A slope that steep on one side is worth
probing on the other, and the mechanism found in iteration 10 predicts the direction — the
wide action distribution is what discovers the finger re-seating motions, and quieter
exploration failed by never learning to hold rather than by being timid. Iteration 12
therefore tests `init_std` **0.5 -> 0.7**, the symmetric probe (the `ClampedLogStdGaussian`
already permits `log_std` up to 1.0, so 0.7 is well inside the existing range and nothing
else needs to change). Expected effect if the mechanism is right: broader early exploration
finds better re-seating strategies, lowering `orient_rmse` and `drop_rate`. The risk is the
obvious one — noisier rollouts and a chattier final policy — which would show as higher
`action_slew` and, if it dominates, a higher composite despite any accuracy gain.

---

## Iteration 12 — exploration `init_std` 0.5 -> 0.7 (status: `discard`)

**What was changed.** In `train.py`, `init_std` from 0.5 to 0.7 (still well inside the
`ClampedLogStdGaussian` range, `log_std_max = 1.0`), on top of the iteration-5 best.
Commit `c6c2e80`.

**Why.** Iteration 10 produced the campaign's steepest single-lever response — lowering
`init_std` to 0.3 cost +0.115 — and diagnosed the mechanism as the wide action
distribution being what discovers the finger re-seating motions. A slope that steep is
worth probing on the other side.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.301136 | +0.062 |
| B = 101 | 0.323180 | +0.049 |
| C = 202 | 0.300684 | -0.011 |

**mean = 0.308333 +/- 0.007424 (s.e.)** — a **discard**, though much milder than iteration
10's. `orient_rmse` 0.194 -> 0.213, `hold_err` 0.154 -> 0.180, `drop_rate` 0.056 -> 0.068,
`action_slew` 0.084 -> 0.090.

**`init_std = 0.5` is therefore an optimum**, not a default that happened to be adequate:
both directions off it are worse, sharply below (+0.115) and mildly above (+0.033). The
asymmetry is itself informative — too little exploration is catastrophic on this task while
too much is merely wasteful, which fits the mechanism from iteration 10.

**What the video shows.** `videos/iter_12_discard.mp4` contains the campaign's most
literal failure: in the last two sampled frames of the second episode the cube is first
below the fingers and then gone entirely, leaving an empty hand. The extra exploration
noise carries through into the deterministic policy as a coarser, less careful grasp, and
on the harder goals it loses the object outright.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** With the reward shape, the update budget and the exploration scale
all now bracketed and sitting at their optima, the remaining untouched dimension is
**credit assignment**. `gamma = 0.99` at 50 Hz control gives an effective horizon of ~100
steps = 2 s, but the task's structure is much shorter: a goal lasts `GOAL_STEPS = 40`
steps = 0.8 s, of which the last 20 are the hold window, and the metric charges error at
every step independently. A discount that reaches two goals into the future makes the value
function average over a goal switch it cannot predict (targets are resampled independently),
which is pure variance in the advantage estimates. Iteration 13 therefore sets `gamma`
**0.99 -> 0.97** in `train.py`, an effective horizon of ~33 steps = 0.66 s, comfortably
inside one goal window. Expected effect: lower-variance advantages and a value function
that models the within-goal transient properly, showing up as better `settle_time` and
`orient_rmse`. The risk is that too short a horizon makes the policy myopic about the
re-seating manoeuvres that pay off only a few tenths of a second later, which would look
like the iteration-7 clamping mode — low slew and drops, worse error.

---

## Iteration 13 — discount `gamma` 0.99 -> 0.97 (status: `discard`)

**What was changed.** In `train.py`, `gamma` from 0.99 to 0.97 — an effective horizon of
~33 steps (0.66 s) instead of ~100 steps (2 s), on top of the iteration-5 best.
Commit `c06aab4`.

**Why.** A goal lasts 40 steps (0.8 s) and targets are resampled independently, so a value
function that looks two goals ahead is averaging over a switch it cannot predict — variance
with no signal in it. Matching the horizon to the goal window should have given cleaner
advantages.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.353755 | +0.115 |
| B = 101 | 0.421689 | +0.147 |
| C = 202 | 0.379058 | +0.067 |

**mean = 0.384834 +/- 0.019822 (s.e.)** — a heavy **discard**, the second-worst result of
the campaign after iteration 10.

The damage is concentrated in exactly one place: `drop_rate` 0.056 -> **0.131**, the worst
of any iteration, while `action_slew` actually *improved* (0.084 -> 0.087, essentially
flat) and `settle_time` improved (0.102 -> 0.107, flat). `orient_rmse` 0.194 -> 0.228 and
`hold_err` 0.154 -> 0.204 follow largely from episodes where the cube was lost.

The reasoning behind the change was wrong in an interesting way. Holding the cube is not a
within-goal concern at all — it is the *long-horizon* part of this task. Letting the cube
creep toward the edge of the palm costs nothing for many steps and then costs everything,
so a policy that only values the next 0.66 s cannot see the price of a sloppy grasp. The
2 s horizon was not averaging over noise; it was the only thing paying for grasp
maintenance. The per-step reorientation error, by contrast, is nearly myopic already.

**What the video shows.** `videos/iter_13_discard.mp4`. The middle row catches the cube
shoved well off-centre toward the right edge of the palm with the fingers splayed beneath
it — the moment before a loss. The policy tracks yaw about as actively as the incumbent but
has stopped defending the grasp.

**Decision.** `discard`. Reset to the iteration-5 commit; the best remains
0.275092 +/- 0.021019.

**Next change and why.** Iteration 13 accidentally demonstrated how expensive drops are and
how sensitive they are to what the policy is paid for: a single knob moved `drop_rate` by a
factor of 2.3. Yet the term that exists specifically to prevent drops — `keep_held`, a
Gaussian on the cube's slip from its rest pose — has never been touched in 13 iterations,
and at weight 0.5 it is half the weight of the reorientation term. `drop_rate` is currently
0.056, worth 0.056 of the 0.275 score (20%), and unlike `orient_rmse` it is a failure mode
rather than a tracking error, so it should be cheaper to remove. Iteration 14 therefore
raises `keep_held`'s weight **0.5 -> 1.0** in `model.py`, putting grasp security on equal
footing with reorientation. Expected effect: `drop_rate` falls toward 0.03 and takes ~0.025
off the score directly. The risk is the trade-off this campaign has seen repeatedly — a
policy that protects the grasp by refusing to turn the cube (the iteration-7 clamping mode)
— which would show as `orient_rmse` rising by more than `drop_rate` falls.

---

## Iteration 14 — `keep_held` weight 0.5 -> 1.0 (status: `keep` — NEW BEST)

**What was changed.** In `model.py`, the `keep_held` reward term's weight from 0.5 to 1.0
(its `std` left at 0.04), on top of the iteration-5 best. Commit `f1dc186`.

**Why.** Iteration 13 accidentally showed how sensitive `drop_rate` is to what the policy
is paid for — one knob moved it by a factor of 2.3 — while the term that exists to prevent
drops had never been touched in 13 iterations and sat at half the weight of the
reorientation term. Drops were 0.056 of the 0.275 score (20%), and unlike tracking error
they are a discrete failure mode, so they should be cheaper to remove.

**What happened.**

| seed | `val_reorient_score` | vs iter-5 best, same seed |
|---|---|---|
| A = 3742 | 0.202826 | -0.036 |
| B = 101 | 0.278487 | +0.004 |
| C = 202 | 0.239806 | -0.072 |

**mean = 0.240373 +/- 0.021843 (s.e.)** against the incumbent 0.275092 +/- 0.021019.
`0.240373 < 0.275092 - 0.021019 = 0.254073`, so a **keep** and the new best, by a
comfortable margin this time rather than the 0.001 of iteration 5. Seed A's 0.202826 is the
best single run of the campaign.

The mechanism is exactly the one intended, and cleanly separated from everything else:
`drop_rate` fell from 0.056315 to **0.020508**, a 64% reduction, which by itself accounts
for 0.036 of the 0.035 improvement in the composite. `orient_rmse` (0.194 -> 0.196) and
`hold_err` (0.154 -> 0.156) are unchanged within noise, and `action_slew` improved slightly
(0.084 -> 0.079). The one cost is `settle_time`, 0.102 -> 0.132 s: the policy is more
careful about when it commits to a rotation. That is a secondary metric and not selected
on, and the trade was clearly worth it.

Notably this did *not* collapse into the iteration-7 clamping mode, which was the risk:
`success_rate` held at 0.850 and the error metrics stayed flat. Paying more for grasp
security bought security without costing accuracy.

**What the video shows.** `videos/iter_14_keep.mp4`, also the new `best_model/policy.mp4`.
This is the best grasp of the campaign to look at: the fingers are wrapped around the
cube's near face from both sides with the thumb planted on top, the cube sits high and
centred in the palm rather than sliding toward an edge, and it stays flat in every sampled
frame — none of the tipping onto a corner seen in iterations 8, 11 and 13. Across frames
the cube is visibly at different yaws, so it is still being turned; it is simply being held
properly while that happens.

**Next change and why.** The cost structure has now shifted for the first time in the
campaign. `orient_rmse` 0.196 is **82%** of the 0.240 score, `0.3*action_slew` 0.024 is 10%,
and `drop_rate` 0.021 is only 8% — drops have gone from the second-largest term to the
smallest, and there is at most 0.02 left there. Accuracy is now almost the whole problem.
Iteration 15 therefore rebalances toward it: `reorient` weight **1.0 -> 1.5** in `model.py`,
with `keep_held` left at its new 1.0. This restores roughly the ratio the two terms had
before iteration 14 while keeping the absolute anti-drop pressure that just worked (the
`action_rate` penalty stays fixed, so this is not a global rescaling). Expected effect:
`orient_rmse` and `hold_err` fall while `drop_rate` holds near 0.02. The risk is a return of
the aggression seen in iterations 1 and 3, which would show as `drop_rate` climbing back
toward 0.05 and `action_slew` rising — and this time the campaign knows exactly what that
costs.

---

## Iteration 15 — `reorient` weight 1.0 -> 1.5 (status: `discard`)

**What was changed.** In `model.py`, the `reorient` term's weight from 1.0 to 1.5, with
`keep_held` left at its new 1.0 and `action_rate` unchanged at -0.05 (so this is a genuine
rebalancing, not a global rescaling). Commit `32f201e`.

**Why.** Iteration 14 changed the cost structure: with `drop_rate` down to 0.021,
`orient_rmse` had become 82% of the score. Restoring roughly the pre-iteration-14 ratio
between the two shaping terms, while keeping the absolute anti-drop pressure that had just
worked, was meant to put that pressure back on accuracy.

**What happened.**

| seed | `val_reorient_score` | vs iter-14 best, same seed |
|---|---|---|
| A = 3742 | 0.305072 | +0.102 |
| B = 101 | 0.288758 | +0.010 |
| C = 202 | 0.262690 | +0.023 |

**mean = 0.285507 +/- 0.012342 (s.e.)** against the incumbent 0.240373 +/- 0.021843 — past
the 0.262216 discard threshold, a **discard**.

The result is worse than a simple trade-off: it lost on *both* axes. `orient_rmse` rose
0.196 -> 0.213 and `hold_err` 0.156 -> 0.180 — the accuracy the change was meant to buy got
*worse* — while `drop_rate` doubled back to 0.044 and `action_slew` rose 0.079 -> 0.095.
This is the iteration-1/iteration-3 pattern a third time, and by now the reading is
unambiguous: on this task, turning up the pressure to reorient does not produce more
accurate reorientation, it produces a policy that disturbs its own grasp and thereby tracks
worse. Accuracy here is *enabled* by grasp stability, not traded against it.

**What the video shows.** `videos/iter_15_discard.mp4` ends with the cube ejected clear of
the hand and lying on the floor to the right, while the hand continues to move. Before that
the fingers are looser and the cube rides further from the palm centre than in the
incumbent's video.

**Decision.** `discard`. Reset to the iteration-14 commit; the best remains
0.240373 +/- 0.021843.

**Next change and why.** Five iterations remain and `orient_rmse` (0.196, 82% of the score)
has not moved since iteration 5, so the remaining budget should go at it from a direction
that is *not* "reward it harder" — that has now failed three times. One lever has never
been examined and bears directly on precision: the **observation noise**. The actor's
observations are corrupted during training (`joint_pos` +/-0.01, `joint_vel` +/-0.05,
`cube_pos` +/-0.002, `cube_quat` +/-0.01, `cube_ang_vel` +/-0.05), but
`prepare.score_checkpoint` explicitly sets `enable_corruption = False`, so **evaluation is
noise-free**. The training noise is therefore a robustness regulariser being paid for out
of precision that the metric never asks for: the policy is learning to be conservative
about a cube pose it cannot trust, and is then scored on a cube pose that is exact.
Iteration 16 sets `enable_corruption=False` on the actor group in `model.py`, matching
training to the evaluation condition. Expected effect: a policy that acts on the true yaw
error rather than a smoothed estimate of it, so lower `hold_err` and `orient_rmse`, and
possibly lower `action_slew` too (less noise chasing). The risk is the standard one for
removing a regulariser — a policy that is sharper but more brittle, which on a
contact-rich task could show up as a higher `drop_rate`.

---

## Iteration 16 — actor trained on noise-free observations (status: `tie`)

**What was changed.** In `model.py`, `enable_corruption=False` on the actor observation
group, so the policy trains on exact observations instead of the corrupted ones
(`joint_pos` +/-0.01, `joint_vel` +/-0.05, `cube_pos` +/-0.002, `cube_quat` +/-0.01,
`cube_ang_vel` +/-0.05). On top of the iteration-14 best. Commit `4c57cab`.

**Why.** `prepare.score_checkpoint` sets `enable_corruption = False`, so evaluation is
noise-free. Training with corrupted observations was therefore buying robustness the metric
never asks for, at the price of precision it does: the policy learns to be conservative
about a cube pose it cannot trust and is then scored on a cube pose that is exact. Since
three attempts to reward accuracy harder had all failed, this attacked the same sub-metric
from the perception side instead.

**What happened.**

| seed | `val_reorient_score` | vs iter-14 best, same seed |
|---|---|---|
| A = 3742 | **0.153053** | -0.050 |
| B = 101 | 0.250155 | -0.028 |
| C = 202 | 0.288933 | +0.049 |

**mean = 0.230714 +/- 0.040412 (s.e.)** against the incumbent 0.240373 +/- 0.021843. The
difference is 0.0097, well inside the incumbent's s.e. of 0.0218, so by the rule this is a
**`tie`**: the protocol cannot resolve it, the incumbent stands, and no further work is
built on this state.

It is worth recording clearly what a frustrating tie this is, because the *means* all moved
the right way and several are the best of the campaign: `orient_rmse` 0.1961 -> **0.1894**,
`hold_err` 0.1564 -> **0.1492**, `action_slew` 0.0793 -> **0.0627** (a 21% cut, and by far
the lowest recorded), with `drop_rate` flat at 0.0225 and `success_rate` flat at 0.848.
Seed A returned **0.153053**, the best single run of the whole campaign by a wide margin
(the previous best was 0.2028).

What defeats it is variance: the seed spread is the largest of any iteration (s.e. 0.040,
seeds ranging 0.153 to 0.289). Removing the observation noise removes a regulariser, and
the run-to-run outcome becomes correspondingly more dispersed — one seed found a much
better policy, one found a slightly worse one. With three seeds this protocol cannot tell
a real 0.01 improvement from that dispersion, and the honest reading is that the change is
*promising but unproven*. Confirming it would need more seeds than the budget allows.

**What the video shows.** `videos/iter_16_tie.mp4` (seed A, the 0.153 run). It is visibly
the tidiest policy of the campaign: the fingers stay wrapped tight around the cube, the
whole hand-plus-cube assembly stays compact and low over the palm, and the cube turns in
small smooth increments with none of the re-grabbing or twitching seen elsewhere. That is
the 0.0627 slew made visible.

**Decision.** `tie`. The incumbent remains iteration 14 at 0.240373 +/- 0.021843, and
iteration 17 starts from the iteration-14 commit, not from this one.

**Next change and why.** With four iterations left, the best use of them is to finish
bracketing the one axis that produced the last confirmed win rather than to open new ones.
`keep_held`'s weight is the only lever in this campaign that improved the score through a
single clean mechanism (iteration 14: `drop_rate` -64%, everything else flat), and it has
been moved exactly once, from 0.5 to 1.0. Iteration 17 takes it to **1.5**. There is at most
0.02 left in `drop_rate` so the upside is bounded, but the downside is informative too: if
1.5 also improves, the axis is worth a final push; if it regresses, then 1.0 is bracketed
as an optimum the way `init_std` and the kernel mix were, and the campaign ends with its
reward configuration fully characterised rather than merely tuned.

---

## Iteration 17 — `keep_held` weight 1.0 -> 1.5 (status: `keep` — NEW BEST)

**What was changed.** In `model.py`, the `keep_held` term's weight from 1.0 to 1.5 (`std`
still 0.04), on top of the iteration-14 best. Commit `16edb2c`.

**Why.** `keep_held`'s weight is the only lever in this campaign that improved the score
through a single clean mechanism, and it had been moved exactly once. The expectation was
a small, bounded gain — at most the 0.02 left in `drop_rate` — and a bracketing of the axis.

**What happened — much more than expected.**

| seed | `val_reorient_score` | vs iter-14 best, same seed |
|---|---|---|
| A = 3742 | 0.174341 | -0.028 |
| B = 101 | 0.241841 | -0.037 |
| C = 202 | 0.175232 | -0.065 |

**mean = 0.197138 +/- 0.022353 (s.e.)** against the incumbent 0.240373 +/- 0.021843.
`0.197138 < 0.240373 - 0.021843 = 0.218530`, a **keep** and the new best — the largest
single improvement of the campaign (-0.043), and the first time the score has gone below
0.2. All three seeds improved.

Every sub-metric improved at once, and not marginally:
`orient_rmse` 0.1961 -> **0.1683**, `hold_err` 0.1564 -> **0.1190** (-24%),
`drop_rate` 0.0205 -> **0.0088** (-57%), `success_rate` 0.850 -> **0.908**,
`settle_time` 0.132 -> 0.114 (recovering what iteration 14 gave up), and
`action_slew` 0.0793 -> **0.0668**. There is no trade-off visible anywhere.

This is the campaign's most important finding and it inverts the assumption the search
started with. Three separate attempts to improve accuracy by rewarding accuracy harder
(iterations 1, 3, 15) all made accuracy *worse*; two attempts to reward grasp security
harder (14, 17) both made accuracy *better*, and by large margins. On a palm-up in-hand
task the yaw error is not primarily a tracking problem — it is a consequence of how well
the cube is seated. A cube that stays cradled and flat can be turned precisely by small
finger motions; a cube that is sliding or tipping cannot be turned precisely at all, no
matter how much the reward insists.

**What the video shows.** `videos/iter_17_keep.mp4`, also the new `best_model/policy.mp4`.
The cube is held in a compact, symmetric cradle with fingers closed around it on both
sides, sitting flat and centred in every one of the 15 sampled frames, and it turns in
small controlled increments. Compared with iteration 14's video the whole assembly is
tighter and the cube sits lower and more securely; compared with the baseline it is a
different behaviour entirely. Across the frames the arrows are near-coincident almost
throughout — consistent with a 0.119 rad hold error and a 91% success rate.

**Next change and why.** The axis is clearly not exhausted: 0.5 -> 1.0 gave -0.035 and
1.0 -> 1.5 gave -0.043, so the response is not even diminishing yet. `drop_rate` is now
0.0088 and can contribute at most another 0.009, so any further gain must come through the
same indirect channel that just delivered — a more stable cradle producing lower
`orient_rmse` (0.168, still 85% of the score) and `hold_err` (0.119). Iteration 18
therefore continues to `keep_held` **1.5 -> 2.0**. Somewhere the term must start to
dominate and produce the clamping mode of iteration 7 (a cube held rigidly and never
turned), which would show as `orient_rmse` rising while `drop_rate` and `action_slew` fall
further; finding that point is exactly what the remaining budget is for.

---

## Iteration 18 — `keep_held` weight 1.5 -> 2.0 (status: `tie`)

**What was changed.** In `model.py`, the `keep_held` term's weight from 1.5 to 2.0 (`std`
still 0.04), on top of the iteration-17 best. Commit `d6e3ffa`.

**Why.** The `keep_held` axis had produced two consecutive keeps with a response that was
not yet diminishing (-0.035 then -0.043). This was expected either to continue, or to find
the point where the term dominates and produces the iteration-7 clamping mode.

**Note on the run.** The previous interactive session was torn down while this iteration's
waiter was pending. The three training runs themselves had already completed normally
(sentinel written 17:25, all three logs carry full metric blocks); only the agent's
wait-task was killed, so nothing was lost or re-run and this row is a normal result.

**What happened.**

| seed | `val_reorient_score` | vs iter-17 best, same seed |
|---|---|---|
| A = 3742 | 0.248147 | +0.074 |
| B = 101 | 0.166215 | -0.076 |
| C = 202 | 0.179428 | +0.004 |

**mean = 0.197930 +/- 0.025397 (s.e.)** against the incumbent 0.197138 +/- 0.022353 — a
difference of 0.0008, far inside the noise. A **`tie`**: the incumbent stands and nothing
is built on this state.

The seed-level detail is what makes this informative rather than empty. The two extremes
are different behaviours, not the same behaviour with different luck. Seed B reached
0.166 — the best single run at this configuration — with `val_success` 0.982 and
`drop_rate` 0.0029. Seed A collapsed to 0.248 with `val_success` **0.753** and
`settle_time` 0.197 s, while still holding the cube almost perfectly (`drop_rate` 0.0098):
that is precisely the predicted clamping mode. Averaged, the sub-metrics show the mechanism
arriving: `drop_rate` 0.0088 -> **0.0049** and `action_slew` 0.0668 -> **0.0514** (both the
best of the campaign), but `orient_rmse` 0.1683 -> 0.1776 and `hold_err` 0.1190 -> 0.1348
going the wrong way, and `settle_time` 0.114 -> 0.130.

So `keep_held = 1.5` is bracketed as an optimum: 1.0 is clearly worse (iteration 17's
keep), 2.0 is level-to-worse and starts making some seeds refuse to turn the cube. At 2.0
the term has begun buying stability the metric no longer needs (drops are worth at most
0.005 now) with accuracy it still charges for.

**What the video shows.** `videos/iter_18_tie.mp4` renders seed A, the collapsed run, and
it is a clear picture of clamping: the cube is gripped tightly and sits almost immobile
across all 15 sampled frames, with the fingers locked around it and the thumb pinned on
top. Compared with the incumbent's video the hand barely re-seats at all. It holds
beautifully and reorients lazily.

**Decision.** `tie`. Reset to the iteration-17 commit; the best remains
0.197138 +/- 0.022353.

**Next change and why.** Two iterations remain. The reward is now fully bracketed on both
of its live axes (kernel mix at 0.5/0.5, `keep_held` at 1.5), so the best remaining
candidate is the one promising result the campaign has not been able to confirm: iteration
16's noise-free actor observations. That change improved *every* sub-metric mean
(`orient_rmse` 0.1961 -> 0.1894, `hold_err` 0.1564 -> 0.1492, `action_slew` 0.0793 ->
0.0627) and produced the best single run seen at the time, but its seed spread was the
campaign's widest (s.e. 0.040) and it fell into a tie. Crucially, it was tested on the
*iteration-14* incumbent, before `keep_held` went to 1.5. The dispersion it showed came
from runs that differed in how well they held the cube — exactly the failure mode iteration
17 then removed — so re-testing it now is not repeating a tie but applying a single change
to a materially more stable incumbent, with a specific reason to expect the variance to be
lower. Iteration 19 therefore sets `enable_corruption=False` on the actor group on top of
the iteration-17 best. Expected effect: `hold_err` and `orient_rmse` below 0.119 and 0.168,
with a tighter seed spread than iteration 16's; if the spread is still ~0.04 the answer is
that this protocol's three seeds simply cannot resolve this change, and that will be
recorded as such.

---

## Iteration 19 — noise-free actor observations, on the iteration-17 best (status: `discard`)

**What was changed.** In `model.py`, `enable_corruption=False` on the actor observation
group, this time on top of the iteration-17 best (`keep_held` 1.5) rather than iteration
14's. Commit `ddebb5e`.

**Why.** Iteration 16 had made this change on a weaker incumbent and produced the campaign's
most tantalising tie: every sub-metric mean improved, but the seed spread was the widest
recorded (s.e. 0.040). The dispersion there came from runs that differed in grasp
stability, which is exactly what raising `keep_held` to 1.5 subsequently fixed, so there
was a specific reason to expect the same change to be *less* variable on the stronger base.

**What happened.**

| seed | `val_reorient_score` | vs iter-17 best, same seed |
|---|---|---|
| A = 3742 | **0.152062** | -0.022 |
| B = 101 | 0.246809 | +0.005 |
| C = 202 | 0.275545 | +0.100 |

**mean = 0.224805 +/- 0.037306 (s.e.)** against the incumbent 0.197138 +/- 0.022353, past
the 0.219491 threshold: a **discard**.

The expectation was wrong in a precise and useful way. The variance did **not** shrink —
s.e. 0.037 versus iteration 16's 0.040, essentially unchanged — so the dispersion was never
about grasp stability. Seed A produced 0.152062, the best single run of the entire campaign
(`hold_err` 0.0793, `success` 0.975, `drop_rate` 0.0020, `action_slew` 0.0480 — every one of
those a campaign record). Seed C produced 0.275545 with `success` 0.738 and `settle_time`
0.205: another clamping collapse. Removing the observation noise makes the *outcome
distribution bimodal* rather than merely wider — some runs find a much better policy, others
fall into holding-without-turning — and which one a seed lands in is not predictable from
anything this campaign can measure.

Two attempts (16 and 19) on two different incumbents both produced a best-in-campaign run
and both failed to clear the decision rule. The honest conclusion, recorded here as the
campaign's main open question: **removing the training-time observation noise probably does
improve this controller, and this three-seed protocol cannot demonstrate it.** Confirming
it would need more seeds, which the fixed budget does not allow. It is not being adopted,
because a rule that is only followed when it agrees with the hypothesis is not a rule.

**What the video shows.** `videos/iter_19_discard.mp4` (seed A, the 0.152 run). It is the
cleanest behaviour recorded: a tight symmetric cradle, the cube flat and centred in every
sampled frame, turning in small smooth increments with the arrows near-coincident
throughout. Watching it next to `best_model/policy.mp4` the difference is visible but small
— this is what a 0.152 run looks like, and it is a shame it could not be confirmed.

**Decision.** `discard`. Reset to the iteration-17 commit; the best remains
0.197138 +/- 0.022353.

**Next change and why (final iteration).** One iteration remains. Every axis touched so far
is bracketed, with one exception: `keep_held`'s **width**. Its weight has been mapped
(0.5 -> 1.0 -> 1.5 keep, 2.0 tie) but its `std` has sat at 0.04 since the baseline, and
0.04 m is very wide for this geometry — the cube's half-edge is 0.022 m, so a slip of 2 cm,
which is most of the way out of the cradle, still scores `exp(-0.25) = 0.78` of the
maximum. Over the range the policy actually operates in, the term is nearly flat: it says
*whether* the cube is held, not *how well*. Iteration 20 tightens it to `std` **0.04 ->
0.025**, which puts the kernel's steep region over slips of 1-2 cm where the real
distinction lies. This is the same lesson that produced the campaign's first win — iteration
2 replaced a kernel that was flat where the policy lived with one that was steep there —
applied to the term that turned out to matter most. Note it is not simply "more anti-drop
pressure": tightening the width *lowers* the term's typical value while raising its
gradient, so it sharpens discrimination without the inflation that pushed iteration 18 into
clamping. Expected effect: lower `hold_err` and `orient_rmse` at an unchanged `drop_rate`.

---

## Iteration 20 — `keep_held` kernel `std` 0.04 -> 0.025 (status: `discard`) — FINAL ITERATION

**What was changed.** In `model.py`, the `keep_held` Gaussian's width from 0.04 to 0.025 m,
weight left at 1.5, on top of the iteration-17 best. Commit `857db74`.

**Why.** `keep_held`'s weight had been mapped but its width never touched. At `std = 0.04`
the kernel is nearly flat over the range the policy actually occupies — the cube's half-edge
is 0.022 m, and a 2 cm slip still scores `exp(-0.25) = 0.78` — so the term distinguishes
*whether* the cube is held far better than *how well*. Tightening it puts the steep region
over slips of 1-2 cm. Unlike raising the weight (which tipped iteration 18 toward clamping),
this *lowers* the term's typical value while raising its gradient, so it sharpens
discrimination without inflating the term.

**What happened.**

| seed | `val_reorient_score` | vs iter-17 best, same seed |
|---|---|---|
| A = 3742 | 0.231317 | +0.057 |
| B = 101 | 0.262560 | +0.021 |
| C = 202 | 0.305479 | +0.130 |

**mean = 0.266452 +/- 0.021497 (s.e.)** against the incumbent 0.197138 +/- 0.022353 — well
past the 0.219491 threshold, a clear **discard**, and consistent across all three seeds.

The mechanism is legible in the sub-metrics and it is the clamping mode again, arrived at by
a new route: `drop_rate` stayed excellent at 0.0124 and `action_slew` fell to 0.0578, but
`settle_time` **ballooned to 0.210 s** (the worst of the campaign, versus 0.114 for the
incumbent), `success_rate` fell to 0.742, `orient_rmse` rose to 0.2367 and `hold_err` to
0.2111. A narrow cradle window makes *any* displacement of the cube expensive — but turning
a cube in the fingers necessarily displaces it a little, so the sharpened term penalises the
very manoeuvre the task requires. The width was not an unexploited axis; 0.04 was doing
useful work by being forgiving.

**Behaviour note.** `videos/iter_20_discard.mp4` was recorded normally and is committed, but
the contact sheet could not be displayed in this session (the image-read path was
unavailable), so — unlike every other iteration — no visual description is given here rather
than a guessed one. The metrics describe the behaviour unambiguously: near-perfect holding,
a policy that takes twice as long to reach the target after a switch and reaches it only
74% of the time.

**Decision.** `discard`. The best remains **iteration 17**, 0.197138 +/- 0.022353.

---

# Campaign summary (budget exhausted: iterations 0-20, 63 training runs)

## Result

| | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `slew` |
|---|---|---|---|---|---|---|
| baseline (iter 0) | 0.317347 +/- 0.006238 | 0.2145 | 0.1817 | 0.0736 | 0.809 | 0.0976 |
| **best (iter 17)** | **0.197138 +/- 0.022353** | **0.1683** | **0.1190** | **0.0088** | **0.908** | **0.0668** |
| change | **-37.9%** | -21.5% | -34.5% | -88.1% | +12.3% | -31.6% |

The final controller differs from the baseline in exactly three numbers:

1. `model.py` — the reorientation kernel is two-scale,
   `0.5*exp(-e^2/0.45^2) + 0.5*exp(-e^2/0.10^2)` instead of `exp(-e^2/0.25^2)` (iteration 2);
2. `model.py` — `keep_held` weight 0.5 -> 1.5 (iterations 14, 17);
3. `train.py` — `num_mini_batches` 4 -> 8 (iteration 5).

Three keeps, two ties, sixteen discards.

## What the campaign learned

**The central finding, which inverts the premise the search began with.** Yaw accuracy on
this task is not won by rewarding yaw accuracy. Three separate attempts to push harder on
the reorientation objective — an L1 error penalty (iter 1), a progress/velocity term
(iter 3), and simply raising the `reorient` weight (iter 15) — all made `orient_rmse`
*worse*, every time via the same route: a policy that disturbs its own grasp cannot track
precisely. Both attempts to pay more for grasp security (iters 14, 17) improved accuracy
substantially and for free. On a palm-up in-hand task the cube's orientation is a
*consequence* of how well it is seated, and the reward should be spent there.

**Shaping beats pressure.** The other win (iter 2) came from changing the *shape* of the
reorientation reward rather than its magnitude: the single Gaussian at `std=0.25` was flat
exactly where the hard goals live (a 0.6 rad error scored 0.003), so those goals were not
worth attempting. Both directions off the resulting 0.5/0.5 mix are worse (iters 8, 9), so
it is a genuine optimum rather than a lucky guess.

**The learning setup was closer to tuned than it looked.** Of four ways to buy more
progress per collected sample, only one helped: finer minibatch splitting, 4 -> 8 (iter 5).
More splitting still (16) was a tie (iter 7), more epochs was a discard (iter 6), and larger
KL steps was a discard (iter 11). `init_std = 0.5` is bracketed as an optimum from both
sides (iters 10, 12), and 0.3 was the campaign's single worst result — the wide action
distribution is what discovers the finger re-seating motions in the first place.

**Two plausible ideas failed for structural reasons worth recording.** A 3-step observation
history (iter 4) degraded everything uniformly: tripling the input width costs more in
sample efficiency than the extra information returns inside a frozen 400-iteration budget.
Shortening the discount to match the goal window (iter 13) more than doubled the drop rate:
holding the cube is the *long*-horizon part of this task — a sloppy grasp costs nothing for
many steps and then costs everything — while yaw tracking is nearly myopic already.

## The campaign's main open question

**Removing the training-time observation noise probably helps, and this protocol cannot
prove it.** Evaluation is noise-free (`score_checkpoint` disables corruption), so the
training noise is a regulariser paid for out of precision the metric never asks for. Tried
twice, on two different incumbents (iters 16, 19), it produced the two best single runs of
the entire campaign — seed A at 0.153053 and 0.152062, with `hold_err` down to 0.0793 and
`success` up to 0.975 — and failed both times on dispersion (s.e. 0.040 and 0.037), because
the outcome distribution becomes *bimodal*: some seeds find a much better policy, others
collapse into holding-without-turning. Three seeds cannot separate those. It was not
adopted, because a decision rule that is only honoured when it agrees with the hypothesis is
not a rule. With a larger seed budget this is the first thing to re-test.

## Honest notes on the run

- All videos were rendered with `MUJOCO_GL=osmesa`; `egl` cannot initialise on this host
  (no `libGL`/`libOpenGL` present). Framing, seed and episode count are untouched.
- `record_video.py`'s contact sheet needs `ffprobe`, which is not installed; the 5x3 sheets
  were rebuilt with `ffmpeg` at `checkpoints/video_grid.png`.
- Iteration 4's video needed a scratchpad wrapper calling the same `view_policy.render_video`
  inside `torch.no_grad()`, because mjlab's history buffer cannot run with grad enabled. No
  repository file was modified.
- Iteration 18's runs completed normally; only the agent's wait-task was killed when a
  session was torn down, so no data was lost or re-run.
- Iteration 20's contact sheet could not be displayed, so its journal entry gives no visual
  description rather than a guessed one.

---

# Final held-out evaluation

With the budget exhausted and the best model fixed at **iteration 17** (commit `16edb2c`),
`test.py` was run once, unmodified, on `best_model/model.pt` (`TEST_SEED = 24601`,
`TEST_NUM_ENVS = 2048` — a different goal/cube sample and twice the batch of the validation
eval). The working tree was first restored to the iteration-17 configuration so that
`build_controller()` and `build_agent_cfg()` match the checkpoint, and
`checkpoints/last_run.json` was pointed at `best_model/model.pt`.

| metric | held-out | validation (3-seed mean) |
|---|---|---|
| **`test_reorient_score`** | **0.177288** | 0.197138 +/- 0.022353 |
| `test_orient_rmse` | 0.148263 rad | 0.168307 |
| `test_hold_err` | 0.095692 rad | 0.118968 |
| `test_drop_rate` | 0.010254 | 0.008789 |
| `test_success` | 0.949585 | 0.908366 |
| `test_settle_time` | 0.092712 s | 0.114276 |

The held-out composite (0.177288) is *better* than the validation mean, and close to this
checkpoint's own validation score (seed A, 0.174341) — the two agree to within 0.003, which
is what one expects when the same policy is scored on two different batches and nothing has
been fitted to either. The 3-seed mean is higher simply because it averages in seeds B and C.
There is no sign of the search having overfitted the validation set: on unseen goals the
final controller reorients the cube to within 8.5 degrees RMS while holding it in 99% of
episodes, and reaches the success threshold on 95% of goals.

Recorded in `results.tsv` on the iteration-17 row (`test_reorient_score`,
`test_orient_rmse`); all other rows keep `NA`, since `test.py` was run exactly once, at the
end, on the final best model only.

**The campaign is complete: 21 iterations (0-20), 63 training runs, one held-out
evaluation.**
