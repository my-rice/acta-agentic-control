# Orcahand Joint-Tracking Tuning — Search Journal

**Run tag**: `exp03`  ·  **Branch**: `orca_tracking_tuning/exp03`

**Seeds** (from `prepare.py`, `results.tsv` column names are seed-agnostic):

| Column | Constant | Value |
|---|---|---|
| `score_seedA` | `prepare.SEED` | `3742` |
| `score_seedB` | `prepare.CONFIRM_SEEDS[0]` | `101` |
| `score_seedC` | `prepare.CONFIRM_SEEDS[1]` | `202` |

Evaluation is fixed at `EVAL_SEED = 777` with `EVAL_NUM_ENVS = 1024`.
Selection metric: `val_track_score = val_track_rmse + 0.015 * val_hold_vel_rmse` (minimize),
decided on the 3-seed mean with the keep / tie / discard rule of PROGRAM.md §1.

Iteration count starts at 0 (the untouched baseline).

---

## Iteration 0 — baseline (commit `6baecd4`)

**Changed**: nothing. `model.py` and `train.py` exactly as the branch starts, run to establish
the reference point: PD gains `HAND_KP = 2.0` / `HAND_KD = 0.1`, `HAND_ACTION_SCALE = 1.0`, the
six baseline observations, and the baseline reward (`track_pos` Gaussian kernel with `std = 0.15`
at weight 1.0, `action_rate` at -0.001, `track_reach` and `track_vel` both inactive at weight 0.0).

**Result**: seed A `0.670153`, seed B `0.665456`, seed C `0.669263` → **mean `0.668291`, s.e. `0.001440`**.
`track_rmse = 0.657`, `hold_rmse = 0.683`, `hold_vel_rmse = 0.739`, `settle_time = 0.322 s`,
`success_rate = 0.190` (i.e. between one and two of the seven held poses are reached at all).
Training is stable and hits the 400-iteration budget on all three seeds; the seed spread is tiny,
which says the outcome is a property of the setup rather than of training luck.

**Video** (`videos/iter_00_baseline.mp4`): the hand sits in a fixed, half-curled posture for the
entire sweep. Fingers never fully extend into `open`/`five` and never fully curl into `fist`; the
thumb barely moves. Frames sampled at four different points of the episode are visually almost
indistinguishable. The policy has converged to a single compromise posture near the average of the
seven poses instead of tracking them.

**Diagnosis**: the reward has no usable gradient in the far field. `track_pos` is
`exp(-err² / std²)` with `std = 0.15`, while the poses ask for up to 1.5 rad of flexion; at an
error of 0.5 rad the kernel is already `exp(-11) ≈ 0` and completely flat, so a joint that is far
from its reference receives no signal telling it which way to move. The only non-saturating term,
the L1 `track_reach`, is switched off at weight 0.0. Parking at the centroid of the pose set is
therefore a local optimum the policy cannot escape.

**Status**: `baseline` — this is the reference for every later iteration.
**Next**: give the reward a far-field gradient (enable the L1 `track_reach` term and widen the
Gaussian kernel) so that reaching the poses at all becomes learnable; per PROGRAM.md §9 step 1,
nothing else is worth tuning until the hand tracks.

---

## Iteration 1 — enable the L1 `track_reach` term (commit `d1f3755`)

**Changed**: in `model.py`, `track_reach` (the mean-absolute joint error, `joint_tracking_l1`)
goes from weight `0.0` to `-1.0`. Nothing else. The narrow `track_pos` Gaussian is deliberately
left at `std = 0.15` so it keeps supplying the fine near-zero shaping while L1 does the far field.

**Hypothesis**: from iteration 0, the failure is the flat far field of the Gaussian kernel. L1 has
a constant-magnitude gradient at any distance, so a joint sitting 1 rad from its reference finally
gets told which way to move, and the centroid posture stops being a local optimum.

**Result**: seed A `0.512716`, seed B `0.550523`, seed C `0.545346` → **mean `0.536195`, s.e. `0.011834`**.
Against the baseline mean `0.668291` with s.e. `0.001440`, the improvement (`-0.132`) is roughly
90× the incumbent's seed noise: **keep**. `track_rmse` falls `0.657 → 0.523`.
Two sub-metrics moved the wrong way and are worth naming: `hold_vel_rmse` rose `0.739 → 0.869`
(the hand now moves, so it also jitters more) and `success_rate` collapsed `0.190 → 0.012`. The
success collapse is not a regression in substance — the baseline's single "success" was the trivial
`open` pose it happened to be parked on, and the new policy no longer parks there.

**Video** (`videos/iter_01_keep.mp4`): the hand is alive. The pinky curls fully and the thumb
tucks and splays across the sweep. But the index, middle and ring fingers stay nearly straight the
whole episode, so `fist` and the low counting poses still read wrong.

**Per-joint diagnostic** (offline rollout of the seed-A checkpoint, 128 envs at `EVAL_SEED`):
the failure is now sharply localized. Peak flexion actually reached versus the 1.4 / 1.5 rad asked:
pinky `1.63 / 1.90` ✓, thumb-mcp `1.90` ✓, but ring `0.72 / 0.76`, middle `0.40 / 0.67`, index
`0.56 / 0.41` ✗. The `abd` joints and the wrist, whose reference is always 0, track to `<0.03` rad.
An open-loop plant probe (constant target 1.4 rad at `KP = 2.0`) reaches `1.34` within the 0.24 s
move window and settles at `1.397`, and raising `KP` to 8 or 20 only adds overshoot because the
2.5 N·m effort limit binds first. **So the plant is not the bottleneck: the policy simply never
commands the curl on those three fingers.**

The pattern across fingers is explained by how often each one is asked to curl in the pose set:
pinky curls in 4 of the 7 poses, ring in 3, middle in 2, index in only 1 (`fist`). Flexion is
learned in exactly that order. This is a credit-assignment failure on rare events, not a physics
or reward-shape failure.

**Status**: `keep`, new best (mean `0.536195`). Seed-A checkpoint copied to `best_model/`.
**Next**: attack the credit assignment rather than the reward shape. `gamma = 0.99` gives an
effective credit horizon of ~100 control steps (2 s, the whole episode) while the causal horizon
of this task is ~10 steps; worse, the pose order is a fresh random permutation each episode and is
not observable, so most of that discounted future is noise the critic cannot predict. Shortening
the horizon should cut advantage variance and let the weak per-joint signal survive.

---

## Iteration 2 — shorter credit horizon, `gamma` 0.99 → 0.95 (commit `212b3a9`)

**Changed**: in `train.py`, `config_pars["gamma"]` from `0.99` to `0.95`. Nothing else.

**Hypothesis**: `gamma = 0.99` discounts ~100 control steps (2 s ≈ the whole episode) into every
value estimate, but an action here stops mattering after ~10 steps, and the remainder of the
episode is a random pose permutation the policy cannot observe. That unobservable future is pure
advantage variance, and it is exactly what drowns the weak per-joint reach signal identified in
iteration 1. A 20-step effective horizon should cover one move plus one hold and discard the rest.

**Result**: seed A `0.371079`, seed B `0.357350`, seed C `0.435625` → **mean `0.388018`, s.e. `0.024131`**.
Against the incumbent mean `0.536195` with s.e. `0.011834`, the improvement (`-0.148`) is ~13× the
seed noise: **keep**. `track_rmse` `0.523 → 0.368`, `settle_time` `0.355 → 0.244 s`, and
`success_rate` recovers `0.012 → 0.381`. The seed spread widened (seed C is a visible straggler),
so the noise floor for later comparisons is now `s.e. ≈ 0.024`.

**Video** (`videos/iter_02_keep.mp4`): distinct postures are now visible frame to frame — the thumb
tucks and splays cleanly and the pinky curls fully — but the index, middle and ring still only
half-close, so `fist` reads as a loose cup rather than a fist.

**Per-joint diagnostic**: the thumb is essentially solved (`t-cmc` RMSE `0.042`, `t-abd` `0.047`,
`t-pip` `0.101`, `t-mcp` `0.192`) and the pinky is close (`0.273 / 0.362`). The whole residual sits
in the index / middle / ring `mcp` and `pip` joints (RMSE `0.35`–`0.65`, peak flexion `0.68`–`1.25`
against a 1.4–1.5 rad reference). Separately, every joint now shows ~1.0–1.4 rad/s of hold
velocity even where the position error is `0.013` rad — a small-amplitude, near-control-rate
buzz — which is why `hold_vel_rmse` climbed `0.869 → 1.348`.

**Key training observation**: `Episode_Reward/track_reach` is still falling essentially linearly at
the end of the budget (`-0.193` at iteration 300, `-0.172` at 350, `-0.154` at 399), with no sign
of a plateau, while `Mean action std` only drifts `0.50 → 0.42` across the whole run. **The runs are
compute-limited, not converged.** That reframes the search: the most valuable changes are the ones
that make each of the 400 frozen iterations move the policy further, not the ones that refine an
already-converged solution.

**Status**: `keep`, new best (mean `0.388018`). Seed-A checkpoint copied to `best_model/`.
**Next**: with the `adaptive` schedule, the learning rate is servoed to hit `desired_kl`, so
`desired_kl = 0.01` is the knob that caps how far the policy can move per iteration. Raising it
should convert the unused headroom into progress within the frozen budget.

---

## Iteration 3 — larger policy step, `desired_kl` 0.01 → 0.03 (commit `f0b0d13`)

**Changed**: in `train.py`, `config_pars["desired_kl"]` from `0.01` to `0.03`. Nothing else.

**Hypothesis**: iteration 2 established that the runs are compute-limited. With
`schedule = "adaptive"` the learning rate is servoed to keep the policy KL at `desired_kl`, so that
number, not the learning rate, is the real speed limit. Tripling it should buy a larger policy
movement per iteration and convert the leftover budget into accuracy.

**Result**: seed A `0.155029`, seed B `0.203797`, seed C `0.246456` → **mean `0.201761`, s.e. `0.026412`**.
Against the incumbent mean `0.388018` with s.e. `0.024131`, the improvement (`-0.186`) is ~8× the
seed noise: **keep**, and the largest single step of the search so far. `track_rmse` `0.368 → 0.181`,
`settle_time` `0.244 → 0.145 s`, `success_rate` `0.381 → 0.619`. No instability: training is smooth
on all three seeds and `Mean action std` now anneals `0.50 → 0.24` instead of getting stuck at 0.42.

**Video** (`videos/iter_03_keep.mp4`): the hand finally does the gestures. `fist` is a real closed
fist with all four fingers curled and the thumb wrapped, `open` is flat, and the counting poses are
distinguishable. What is visible now is quality rather than gross failure: the fingers snap into a
pose and visibly rebound before settling, and there is a fine tremor during the holds.

**Per-joint diagnostic**: the reach problem is gone. Every finger `mcp` / `pip` now reaches
`1.36`–`1.59` rad against the 1.4 / 1.5 rad references (previously `0.68`–`1.25`). Worst joints are
now `m-mcp` `0.319` and `m-pip` `0.245`; everything else is at or below `0.18`.

**Time-resolved diagnostic** (RMSE by index within the 18-step hold window): `0.082` at the first
step of a hold, then a jump to **`0.285` one step later** with joint velocity spiking to `3.0` rad/s,
decaying over ~7 steps to a **flat residual of `0.123`** for the rest of the hold. Move steps
average `0.094`, hold steps `0.151`. So the residual error has two distinct parts: a large
**post-arrival rebound** — the hand carries its feedforward push past the target and has to come
back — and a **steady-state offset of ~0.12 rad** that never goes away. `Episode_Reward/track_reach`
is now clearly flattening (`-0.047` at iteration 300, `-0.038` at 399), so raw learning speed is no
longer the binding constraint.

**Status**: `keep`, new best (mean `0.201761`). Seed-A checkpoint copied to `best_model/`.
**Next**: attack the rebound. The policy only ever sees the reference at the current instant, so it
cannot know a move is about to end and has no reason to start decelerating; it discovers the stop
only after overshooting. Give it a reference lookahead.

---

## Iteration 4 — reference lookahead observation (commit `a2fce47`)

**Changed**: in `model.py`, a new observation term `ref_ahead` (`joint_ref_lookahead`) that
evaluates the reference schedule at `t + 3`, `t + 6` and `t + 12` control steps and concatenates
the three 17-D vectors. A move lasts 12 steps, so the horizons span mid-move to just past its end.
The actor observation grows from 102 to 153 dimensions.

**Hypothesis**: the post-arrival rebound measured in iteration 3 exists because the policy cannot
see a move ending. The whole reference is fixed at reset, so the future is legitimately available
(PROGRAM.md §3 lists reference lookahead explicitly); with it the policy can start decelerating
before the target instead of discovering the stop by flying past it.

**Result**: seed A `0.265988`, seed B `0.325889`, seed C `0.361003` → **mean `0.317627`, s.e. `0.027738`**.
Against the incumbent mean `0.201761` with s.e. `0.026412`, this is `+0.116`, ~4× the noise in the
wrong direction: **discard**. Every sub-metric got worse in step (`track_rmse` `0.181 → 0.292`,
`settle_time` `0.145 → 0.219 s`, `hold_vel_rmse` `1.393 → 1.705`, `success_rate` `0.619 → 0.516`).

**Video** (`videos/iter_04_discard.mp4`): qualitatively a step backwards to something close to
iteration 2 — the poses are recognizable, but the fingers do not close fully and `fist` is loose
again. No sign of the smoother approach the change was meant to buy.

**Why it failed**: `Episode_Reward/track_reach` at the end of the run is `-0.092`, against `-0.038`
for the incumbent, and its curve is still steep — the run is *more* compute-limited than before,
not less. Half again as many input dimensions, all of them slow-varying copies of information the
policy already partly has, means more parameters to fit and a longer warm-up for the observation
normalizer, and iteration 3 showed the budget was already the binding constraint. The idea may
still be right, but it cannot pay for a 50% wider observation inside a frozen 400-iteration budget.
If it is retried it should be one horizon, not three, and probably as a *delta* against the current
reference rather than as an absolute copy of it.

**Status**: `discard`. The incumbent (iteration 3, `f0b0d13`, mean `0.201761`) stands; `model.py`
and `train.py` are reset to that state before the next candidate.
**Next**: the rebound and the ~0.12 rad steady-state offset are still the two error sources, but
they have to be attacked without paying for new observation dimensions. The reward is the cheaper
instrument: enable the `track_vel` kernel, which rewards matching the reference velocity and is
therefore a direct penalty on both the overshoot and the hold-window buzz.

---

## Iteration 5 — enable the `track_vel` velocity kernel (commit `95f20a0`)

**Changed**: in `model.py`, `track_vel` (per-joint Gaussian on the joint-velocity error,
`std = 1.0`) from weight `0.0` to `+0.5`. No new observations, no change to `train.py`.

**Hypothesis**: this term is nearly free during a move — the reference velocity peaks around
10 rad/s there, so the `std = 1.0` kernel is saturated flat and exerts no pull — but at a hold the
reference velocity is exactly 0, so it becomes a direct reward for standing still. That is aimed
straight at the two defects measured in iteration 3: the 3 rad/s rebound spike just after arrival
and the residual hold buzz.

**Result**: seed A `0.227617`, seed B `0.262284`, seed C `0.292680` → **mean `0.260860`, s.e. `0.018796`**.
Against the incumbent mean `0.201761` with s.e. `0.026412`, this is `+0.059`, more than twice the
noise in the wrong direction: **discard**.

The mechanism worked; the trade did not. `hold_vel_rmse` did fall as intended, `1.393 → 1.253`,
worth `-0.002` on the composite. But `track_rmse` rose `0.181 → 0.242`, worth `+0.061`. Since
`track_score` weights the smoothness term at only `lambda = 0.015`, buying smoothness with any
position accuracy at all is a losing exchange at this stage — the velocity term has to compete for
the same limited training budget, and position is what the metric is made of.

**Video** (`videos/iter_05_discard.mp4`): visibly calmer than iteration 3, with much less tremor in
the holds, but the poses are softer — the fingers stop short of full flexion and `fist` is loose.
A tidier hand doing a less accurate job.

**Status**: `discard`. The incumbent (iteration 3, `f0b0d13`, mean `0.201761`) stands. Two
consecutive iterations with no new best.
**Next**: a pattern is now visible across the five completed candidates. Both wins (`gamma`,
`desired_kl`) made the *existing* objective learn faster; both losses (extra observations, an extra
reward term) made the learning problem *harder* inside a budget that iteration 3 showed is still
the binding constraint. Follow the winning direction and push the same knob again: `desired_kl`
`0.03 → 0.06`.

---

## Iteration 6 — `desired_kl` 0.03 → 0.06 (commit `94b0186`)

**Changed**: in `train.py`, `config_pars["desired_kl"]` from `0.03` to `0.06`. Nothing else.

**Hypothesis**: the same lever that produced the largest gain of the search in iteration 3, applied
again. Iteration 3 raised the per-iteration policy step 3× with no instability, so there was reason
to think the cap, not the algorithm, was still binding.

**Result**: seed A `0.167228`, seed B `0.144885`, seed C `0.188402` → **mean `0.166838`, s.e. `0.012564`**.
Against the incumbent mean `0.201761` with s.e. `0.026412`, the improvement (`-0.035`) exceeds the
incumbent's seed noise: **keep**. `track_rmse` `0.181 → 0.145`, `settle_time` halves again
`0.145 → 0.081 s`, `success_rate` `0.619 → 0.810`. The gain is smaller than iteration 3's and comes
mostly from seeds B and C (seed A is marginally worse), so this knob is clearly into diminishing
returns; pushing it a third time is not worth an iteration. Still no instability — `Mean action
std` rises to `0.58` mid-run before annealing to `0.28`.

**Video** (`videos/iter_06_keep.mp4`): the crispest hand so far. Poses are reached quickly and held,
`fist`, `open` and the counting gestures are all unambiguous. What remains visible is a short
bounce as each finger arrives and a persistent fine tremor through the holds.

**Time-resolved diagnostic**: the error profile has the same two-part shape as iteration 3 and it is
now the whole story. Within a hold, RMSE peaks at **`0.294` one step after arrival** with velocity
spiking to `3.1` rad/s, decays over ~6 steps, and then sits at a **flat `0.1355` for the remaining
11 steps**. Move steps average `0.105`, hold steps `0.165`. The flat tail is the larger of the two
contributions and it is a *steady-state* error against a *static* reference — the servo is not the
cause (the open-loop probe settles to within `0.003` rad), so the policy is simply commanding a
target that is systematically off.

**Why it cannot fix that**: the exploration noise is far larger than the error being chased. Action
std is `0.5`–`0.58` for most of training and still `0.28` at the end, i.e. every commanded joint
target is dithered by ±0.28 rad, while the residual to be removed is `0.135` rad. The `track_pos`
Gaussian has `std = 0.15`, so under that much action noise it is saturated to ≈0 even when the mean
action is perfect, and it contributes almost no gradient toward fine precision. The policy is
resolution-limited by its own exploration.

**Status**: `keep`, new best (mean `0.166838`). Seed-A checkpoint copied to `best_model/`.
**Next**: let the exploration anneal much further by cutting `entropy_coef` from `0.005` to
`0.0005`. Reach is no longer the hard part — the L1 term and the large KL step handle it — so the
entropy bonus is now buying exploration the policy does not need at a price (precision) it can no
longer afford.

---

## Iteration 7 — `entropy_coef` 0.005 → 0.0005 (commit `99495de`)

**Changed**: in `train.py`, `config_pars["entropy_coef"]` from `0.005` to `0.0005`. Nothing else.

**Hypothesis**: from iteration 6, the policy is resolution-limited by its own exploration noise
(±0.28 rad at the end of training against a 0.135 rad residual). Weakening the entropy bonus by 10×
should let the action std anneal much further and expose the fine gradient of the `track_pos`
kernel.

**Result**: seed A `0.276175`, seed B `0.384047`, seed C `0.393963` → **mean `0.351395`, s.e. `0.037719`**.
Against the incumbent mean `0.166838` with s.e. `0.012564`, this is `+0.185`, ~15× the noise in the
wrong direction and the worst regression of the search: **discard**. `success_rate` falls
`0.810 → 0.530`, `track_rmse` `0.145 → 0.329`.

**Why it failed — and what it revealed**: the final action std is barely different (`0.25` here
against `0.28` for the incumbent), so the change did *not* do what it was meant to do. What it
removed was the *shape* of the schedule. With `entropy_coef = 0.005` the std **rises** from `0.50`
to `0.58` over the first ~150 iterations and only then anneals; with `0.0005` it decays
monotonically from the start. That mid-training widening is not incidental — it is when the policy
is learning to reach the far poses, and suppressing it costs half the successes. Exploration, not
precision, is still the scarce resource at this budget.

**Video** (`videos/iter_07_discard.mp4`): back to loose, half-formed gestures; `fist` does not
close and several counting poses are ambiguous.

**Status**: `discard`. The incumbent (iteration 6, `94b0186`, mean `0.166838`) stands. One
consecutive iteration with no new best.
**Next**: the resolution limit is real but the entropy coefficient is the wrong instrument, because
it controls exploration and precision with a single number. `HAND_ACTION_SCALE` separates them: the
distribution's std lives in *action* units, so halving the scale to `0.5` halves the exploration
noise measured in *radians of joint target* — the precision that matters — while leaving the
entropy bonus, and therefore the exploration schedule that iteration 7 just proved valuable,
completely untouched. The policy simply has to output ~2.8 instead of ~1.4 for full flexion.

---

## Iteration 8 — `HAND_ACTION_SCALE` 1.0 → 0.5 (commit `a3a3c70`)

**Changed**: in `model.py`, `HAND_ACTION_SCALE` from `1.0` to `0.5`. Nothing else.

**Hypothesis**: as set out above — halve the radians of joint target that one unit of exploration
noise corresponds to, buying precision without touching the entropy schedule.

**Result**: seed A `0.189623`, seed B `0.360772`, seed C `0.250837` → **mean `0.267077`, s.e. `0.050069`**.
Against the incumbent mean `0.166838` with s.e. `0.012564`: `+0.100`, **discard**. Note the seed
spread is the widest of the whole search (`0.19` to `0.36`), which is itself a symptom.

**Why it failed**: the entropy bonus regulates entropy in *action* units, so PPO simply inflated the
distribution to compensate. `Mean action std` climbs to `0.88` here against `0.58` for the
incumbent — in joint-target radians that is `0.44` versus `0.58`, i.e. the intended halving never
happened and what actually changed was that the network now has to emit outputs twice as large to
reach the same poses. Less exploration in joint space, a harder mapping to fit, and the same
precision.

Taken with iteration 7, this closes off the whole approach: the entropy bonus pins the exploration
at roughly 0.5 rad of joint-space dither no matter how the action is scaled, and every attempt to
go below that has cost more in reach than it returned in precision. **Exploration is the scarce
resource at this budget, and ~0.5 rad is close to the right amount.**

**Video** (`videos/iter_08_discard.mp4`): fingers move sluggishly and stop short; several poses are
only approximated, and the run-to-run inconsistency visible in the seed spread shows up as a
generally unconvincing `fist`.

**Status**: `discard`. The incumbent (iteration 6, `94b0186`, mean `0.166838`) stands. Two
consecutive iterations with no new best.
**Next**: stop trying to shrink the noise and instead shape the reward to match it. During training
the typical joint error is ~0.4 rad, but `track_pos` is a Gaussian with `std = 0.15`, so it returns
`exp(-7) ≈ 0.0008` — the kernel is switched off for essentially the entire run and all the shaping
is coming from the L1 term, whose gradient is constant and therefore says nothing about being
*close*. Widening it to `std = 0.35` puts the kernel back inside the operating range and restores a
pull that strengthens as the joint approaches its reference.

---

## Iteration 9 — widen the tracking kernel, `track_pos` std 0.15 → 0.35 (commit `e24f85d`)

**Changed**: in `model.py`, the `std` of the `track_pos` Gaussian from `0.15` to `0.35`. Nothing else.

**Hypothesis**: as above — match the reward's resolution to the policy's. At `std = 0.15` the kernel
returns `exp(-7) ≈ 0` at the ~0.4 rad errors that dominate training, so it was contributing nothing
and the entire objective was effectively the L1 term, whose constant gradient cannot distinguish
"close" from "very close".

**Result**: seed A `0.112975`, seed B `0.112829`, seed C `0.112976` → **mean `0.112927`, s.e. `0.000049`**.
Against the incumbent mean `0.166838` with s.e. `0.012564`, the improvement (`-0.054`) is ~4× the
noise: **keep**, and the best result of the search. `track_rmse` `0.145 → 0.091`, `settle_time`
`0.081 → 0.016 s`, and **`success_rate` reaches `1.000`** — every held pose in the validation batch
is now reached within the threshold. The three seeds agree to five decimal places, so this
configuration is not a lucky run: the noise floor collapses from `s.e. = 0.0126` to `0.00005`, and
every later candidate has to clear a correspondingly tighter bar.

**Video** (`videos/iter_09_keep.mp4`): clean, decisive gestures. Fingers travel to each pose and
stop, with no visible bounce and no tremor during the holds.

**Diagnostic — and a correction to iterations 3 and 6.** The per-hold breakdown was being read
wrongly. Averaging the hold windows by their index mixes the six post-move holds with the *first*
hold of the episode, which is not a hold at all in the relevant sense: the hand starts at a random
posture near home and the first waypoint is a randomly chosen pose up to 1.5 rad away, so that
window is a large step response. Separating them:

| window | steps | RMSE (rad) | joint velocity (rad/s) |
|---|---|---|---|
| episode-start segment | 18 | `0.2726` | `3.886` |
| move steps | 72 | `0.0719` | `3.608` |
| post-move holds | 108 | `0.0029` | `0.027` |

So what earlier entries called a "post-arrival rebound" and a "steady-state offset" was the
episode-start transient leaking into the average. The genuine steady-state behaviour is now
excellent — 0.003 rad of error and 0.03 rad/s of motion during a hold, i.e. the hand is
motionless and on target. **About 78% of `track_rmse²` and essentially all of `hold_vel_rmse` now
come from the single 18-step window at the start of the episode**, where the hand has to cross up
to 1.5 rad from a standing start; the rest is lag during the 0.24 s min-jerk transitions.

**Status**: `keep`, new best (mean `0.112927`). Seed-A checkpoint copied to `best_model/`.
**Next**: both remaining error sources are the same physical problem — how fast the hand can cross a
large gap — and that is set by the servo, not by the policy. At `HAND_KP = 2.0` the actuator only
saturates its 2.5 N·m limit while the error exceeds 1.25 rad, so it decelerates early in every
large move. Stiffen the servo to `KP = 8.0` and raise `KD` to `0.2` with it, which keeps the damping
ratio where it is (`zeta ≈ 0.46`) instead of trading the excellent hold behaviour for overshoot.

---

## Iteration 10 — stiffen the servo, `HAND_KP` 2 → 8 and `HAND_KD` 0.1 → 0.2 (commit `c06f63a`)

**Changed**: in `model.py`, `HAND_KP` from `2.0` to `8.0` and `HAND_KD` from `0.1` to `0.2`, i.e.
one change to the low-level servo with the damping ratio deliberately held constant.

**Hypothesis**: iteration 9 localized the residual error in gap-crossing. A 4× stiffer servo keeps
the actuator against its 2.5 N·m limit for far longer during a large move (at `KP = 2` the limit is
only active while the error exceeds 1.25 rad), which should shorten every approach.

**Result**: seed A `0.113347`, seed B `0.112559`, seed C `0.163738` → **mean `0.129881`, s.e. `0.016930`**.
Against the incumbent mean `0.112927` with s.e. `0.000049`: `+0.017`, **discard**.

**Why it failed**: `track_rmse` is unchanged to three decimals (`0.0913` against `0.0907`) — the
extra stiffness bought *no* accuracy at all. The startup segment measures `0.2722` RMSE against the
incumbent's `0.2726`. That is the informative part: the policy was already commanding targets well
past the reference to hold the actuator in saturation, so the servo gain was never what limited the
approach — the frozen 2.5 N·m effort limit is. What the stiffer servo did add is chatter,
`hold_vel_rmse` `1.480 → 2.573` (`+0.016` on the composite, essentially the whole regression), plus
one bad seed. Post-move holds stay excellent (`0.0025` rad), so the extra velocity is again the
startup window, now approached more violently at `4.12` rad/s.

**Video** (`videos/iter_10_discard.mp4`): very similar to iteration 9 to the eye, which matches the
identical `track_rmse`; the difference is a faster, harder snap into the first pose of the episode.

**Status**: `discard`. The incumbent (iteration 9, `e24f85d`, mean `0.112927`) stands. One
consecutive iteration with no new best.
**Next**: since gap-crossing speed is set by frozen hardware, stop trying to make the hand faster
and align the *objective* with the metric instead. `track_score` is an RMS error, so it weights a
0.7 rad error 100× more than a 0.07 rad one; the reward does the opposite — L1 weights them 10:1
and the Gaussian kernel is flat out at 0.7 rad, so nothing in the reward is especially exercised by
exactly the large startup errors where 78% of the metric lives. Add a quadratic error term.

---

## Iteration 11 — quadratic `track_sq` error term (commit `059d352`)

**Changed**: in `model.py`, a new reward term `track_sq` (`joint_tracking_l2`, the mean squared
joint error) at weight `-1.0`, alongside the existing L1 and Gaussian terms.

**Hypothesis**: make the reward's emphasis match the metric's. `track_score` is an RMS error and so
weights a 0.7 rad error 100× a 0.07 rad one; L1 weights them 10:1 and the Gaussian is saturated at
0.7 rad. A squared term is the piece that was missing.

**Result**: seed A `0.113679`, seed B `0.113167`, seed C `0.112741` → **mean `0.113196`, s.e. `0.000271`**.
Against the incumbent mean `0.112927` with s.e. `0.000049`: `+0.00027`, which is larger than the
incumbent's (now extremely small) noise, so formally a **discard** — but the honest reading is that
the change did nothing at all, a 0.24% difference. `track_rmse` even improved a hair
(`0.090587` against `0.090728`) and was cancelled by a slightly worse `hold_vel_rmse`
(`1.507` against `1.480`). `success_rate` stays at `1.000`.

**Video** (`videos/iter_11_discard.mp4`): indistinguishable from iteration 9.

**Interpretation**: the reward was not what was holding the policy back. Combined with iteration 10,
the picture is that the controller has reached the plateau set by the frozen hardware. A timing
analysis supports it: model the startup approach as crossing the gap in time `T`, which makes the
window's position RMSE grow like `sqrt(T)` and its velocity RMSE fall like `1/sqrt(T)`. Substituting
into `track_rmse + 0.015 * hold_vel_rmse` and differentiating, the composite keeps improving as `T`
shrinks all the way down to `T ≈ 0.04 s`, while a 1.4 rad bang-bang move under the frozen 2.5 N·m
limit cannot be done in less than `≈ 0.12 s` — which is exactly the time the policy takes. **The
episode-start approach is already at the hardware floor, and it is on the side of the trade where
going faster would still help.** There is nothing left to win there.

**Status**: `discard`. The incumbent (iteration 9, `e24f85d`, mean `0.112927`) stands. Two
consecutive iterations with no new best.
**Next**: that leaves the 0.24 s min-jerk transitions, whose `0.0719` RMSE is the only remaining
term with real headroom. During one of those the reference reaches ~11 rad/s, and the servo's own
damping term `KD * qdot = 0.1 * 11 ≈ 1.1 N.m` fights the motion — nearly half the 2.5 N·m budget
spent resisting the very movement being commanded, on top of the ~0.9 N·m the acceleration needs.
Cutting `HAND_KD` to `0.02` hands that torque back. The holds can afford it: they now sit at
0.027 rad/s under active policy control, not because the servo is damping them.

---

## Iteration 12 — `HAND_KD` 0.1 → 0.02 (commit `0aa21d9`)

**Changed**: in `model.py`, `HAND_KD` from `0.1` to `0.02`. Nothing else.

**Hypothesis**: as above — recover the ~1.1 N·m the servo's damping term spends opposing motion at
transition speed, from a frozen 2.5 N·m budget.

**Result**: seed A `0.112689`, seed B `0.112816`, seed C `0.113026` → **mean `0.112844`, s.e. `0.000098`**.
Against the incumbent mean `0.112927` with s.e. `0.000049`, the improvement is `-0.000083`, which
just clears the `sem_best` threshold: **keep** by the rule in PROGRAM.md §1.

That verdict deserves a caveat rather than a celebration. The margin is 0.07%, and it only counts as
a keep because iteration 9's three seeds happened to agree to five decimals, making `sem_best`
anomalously small (`0.000049`); this candidate's own s.e. is twice that. It is a new best on the
protocol's terms and is recorded as such, but nobody should read it as a real advance.

The hypothesis was also wrong about *where* the gain would come from: `track_rmse` is unchanged
(`0.090767` against `0.090728`), so freeing the torque did not improve transition tracking at all.
The whole difference is a slightly quieter hand (`hold_vel_rmse` `1.480 → 1.472`) and marginally
tighter holds (post-move hold RMSE `0.0029 → 0.0021`, velocity `0.027 → 0.005` deep in the hold).

**Video** (`videos/iter_12_keep.mp4`): visually identical to iteration 9 — accurate, decisive
gestures with no bounce and no tremor.

**Status**: `keep`, new best (mean `0.112844`). Seed-A checkpoint copied to `best_model/`.
**Where the search now stands**: three successive attempts at the residual (a stiffer servo, a
quadratic reward, less servo damping) have all left `track_rmse` at `0.0906`–`0.0913`. The error
budget explains why. The episode-start approach is at the bang-bang limit of the frozen 2.5 N·m
actuator, and the transition lag of `0.072` rad at ~11 rad/s corresponds to about a third of one
control step at the frozen 50 Hz — both are floors set by the task definition, not by the
controller. The remaining freedom is in how well PPO finds the optimum inside those floors, and the
one parameter that proved to matter most there was the tracking-kernel width. `0.35` was a first
guess that produced the search's biggest late gain; the optimum is unlikely to sit exactly on it.
**Next**: widen it further, to `std = 0.5`.

---

## Iteration 13 — tracking-kernel std 0.35 → 0.5 (commit `bf6d924`)

**Changed**: in `model.py`, the `std` of the `track_pos` Gaussian from `0.35` to `0.5`.

**Hypothesis**: `0.35` was a first guess for the width that produced the search's biggest late gain
(iteration 9, `0.15 → 0.35`), so the optimum was unlikely to sit exactly there. If the sensitivity
that made that change work is still live, another 40% of width should move the number again.

**Result**: seed A `0.112805`, seed B `0.112922`, seed C `0.112638` → **mean `0.112788`, s.e. `0.000082`**.
Against the incumbent mean `0.112844` with s.e. `0.000098`, the difference is `-0.000056`, smaller
than the incumbent's seed noise: **tie**. The incumbent stands and nothing is built on this branch.

Every sub-metric matches to three decimals (`track_rmse 0.0907` against `0.0908`, `hold_vel_rmse`
`1.476` against `1.472`, `success_rate 1.000` in both).

**Video** (`videos/iter_13_tie.mp4`): indistinguishable from iterations 9 and 12.

**Interpretation**: the objective is now flat in this parameter over at least `0.35`–`0.5`. That is
the expected shape — widening from `0.15` mattered because the kernel was *switched off* at the
policy's operating error, and once it is switched on, its exact width stops being important. It also
means the sensitivity that drove the late search is exhausted.

**Status**: `tie`. The incumbent (iteration 12, `0aa21d9`, mean `0.112844`) stands. One consecutive
iteration with no new best.
**Next**: one more pass at the lever with the best record in this search. `desired_kl` produced the
two largest gains (iterations 3 and 6) and was last raised at iteration 6, before the reward fix
that changed the whole optimization landscape. `0.06 → 0.12`.

---

## Iteration 14 — `desired_kl` 0.06 → 0.12 (commit `fbb2efb`)

**Changed**: in `train.py`, `config_pars["desired_kl"]` from `0.06` to `0.12`.

**Hypothesis**: as above — the lever with the best record in this search, retried after the reward
fix of iteration 9 reshaped the optimization problem.

**Result**: seed A `0.113471`, seed B `0.113170`, seed C `0.112976` → **mean `0.113206`, s.e. `0.000144`**.
Against the incumbent mean `0.112844` with s.e. `0.000098`: `+0.00036`, past the threshold:
**discard**. `track_rmse` is again unchanged (`0.0907`); the small loss is in `hold_vel_rmse`
(`1.472 → 1.501`).

**Interpretation**: this knob is finished. It doubled twice with large gains while the policy was
under-trained (iterations 3 and 6), gave nothing the third time, and the run is no longer
compute-limited in the way that made it work.

**Status**: `discard`. The incumbent (iteration 12, `0aa21d9`, mean `0.112844`) stands. Two
consecutive iterations with no new best.
**Next**: back to the startup window with a sharper look at the numbers. Reconstructing the
per-step error there (the reported RMS is diluted by six near-perfect segments, so multiply by
`sqrt(7)`), the hand crosses the gap as `0.714 → 0.601 → 0.488 → 0.342 → 0.184 → 0.057` rad over six
control steps. The implied peak acceleration is only ~37 rad/s², i.e. a few tenths of a newton-metre
against a 2.5 N·m limit — the approach is *not* torque-saturated, so it is not at the hardware floor
after all; the policy is simply not commanding hard enough. With `HAND_ACTION_SCALE = 1.0` and
`KP = 2.0`, saturating the actuator requires commanding 1.25 rad past the current position, which is
a large network output. Doubling the scale to `2.0` halves the output needed for the same overdrive
— and it is the mirror image of iteration 8, whose halving clearly hurt.

---

## Iteration 15 — `HAND_ACTION_SCALE` 1.0 → 2.0 (commit `5f38af8`)

**Changed**: in `model.py`, `HAND_ACTION_SCALE` from `1.0` to `2.0`.

**Hypothesis**: as above — make actuator overdrive cheaper to command, and widen joint-space
exploration, which iteration 8 showed is the scarce resource.

**Result**: seed A `0.113534`, seed B `0.113297`, seed C `0.120838` → **mean `0.115890`, s.e. `0.002475`**.
Against the incumbent mean `0.112844`: `+0.003`, **discard**, with one straggler seed. `track_rmse`
`0.0911` — unchanged yet again — and `hold_vel_rmse` up to `1.654`.

**Correction to iteration 14's reasoning**: the "~37 rad/s²" acceleration figure that motivated this
candidate was wrong, and this run is what prompted rechecking it. The reconstructed per-step
sequence is an RMS over all 17 joints, most of which do not move at all; if roughly 8 joints are
travelling, a drop of `0.113` in the aggregate RMS corresponds to about `0.164` rad of real motion
per joint in one 0.02 s step, i.e. **8.2 rad/s reached within the first control step**, which is an
acceleration of ~410 rad/s² and *is* the 2.5 N·m limit. The startup approach was torque-saturated
all along, which is also why it takes ~6 steps ≈ 0.12 s, exactly the bang-bang time computed in
iteration 11. Nothing about the action interface could have helped, and the result confirms it.

**Video** (`videos/iter_15_discard.mp4`): the same gestures, with a slightly less settled hand.

**Status**: `discard`. The incumbent (iteration 12, `0aa21d9`, mean `0.112844`) stands. Three
consecutive iterations with no new best.

**Where this leaves the search**: `track_rmse` has now measured `0.0906`–`0.0913` across nine
configurations spanning both PD gains, the action scale, the kernel width, `desired_kl`, and an
extra reward term. That is not a coincidence but a floor, and the error budget says what sets it:
78% of it is an 18-step episode-start window crossing up to 1.5 rad under a frozen 2.5 N·m limit,
and most of the rest is ~1/3 of a control step of lag at the frozen 50 Hz. Neither is reachable
from `model.py` or `train.py`.
**Next**: one idea remains that targets the lag term specifically and has not been tested in its
cheap form — a *single-step* reference lookahead expressed as a delta (17 dimensions), rather than
iteration 4's three absolute horizons (51 dimensions) which drowned a then-compute-limited run.
The runs now converge well inside the budget, so the objection that sank iteration 4 no longer
holds.

---

## Iteration 16 — one-step reference-delta observation (commit `4faccfa`)

**Changed**: in `model.py`, one new observation term `ref_step` (`joint_ref_step_delta`): how far
the reference will move over the next control step, as a 17-D delta. The actor observation goes
from 102 to 119 dimensions — against 153 for iteration 4's version.

**Hypothesis**: the transition lag is about a third of one control step, so one step of lookahead is
the horizon that matters, and a delta is a smaller, better-conditioned input than a second absolute
copy of the reference. Iteration 4 failed because it cost half again as many inputs to a
compute-limited run; the runs now converge inside the budget, so that objection is gone.

**Result**: seed A `0.112882`, seed B `0.113065`, seed C `0.112931` → **mean `0.112959`, s.e. `0.000055`**.
Against the incumbent mean `0.112844` with s.e. `0.000098`: `+0.000115`, just past the threshold:
**discard**.

The mechanism did work, though, and this is the first candidate since iteration 12 where anything
moved in the right direction: `track_rmse = 0.090635` is the **lowest of the whole search**
(incumbent `0.090767`, and nine configurations have now bracketed `0.0906`–`0.0913`). It was
cancelled by `hold_vel_rmse` drifting to `1.488` from `1.472`, which at `lambda = 0.015` is worth
more than the position gain. So the diagnosis was right and the size of the prize was simply too
small: one control step of lag is worth ~0.0001 on a score of `0.1128`.

**Video** (`videos/iter_16_discard.mp4`): identical to the incumbent to the eye.

**Status**: `discard`. The incumbent (iteration 12, `0aa21d9`, mean `0.112844`) stands. Four
consecutive iterations with no new best.
**Next**: one candidate left before the stop condition in PROGRAM.md §10 triggers. The remaining
untested knob is the observation noise: `joint_pos` is corrupted by ±0.01 rad during training while
the hold error is now `0.002` rad, so the policy is being asked to do fine control through a
disturbance five times larger than the quantity it is controlling — and evaluation is noiseless, so
nothing is being bought in exchange.

---

## Iteration 17 — remove the observation noise (commit `080477d`)

**Changed**: in `model.py`, the `Unoise` corruption is dropped from both `joint_pos` (±0.01 rad) and
`joint_vel` (±0.05 rad/s).

**Hypothesis**: the hold error is now `0.002` rad, so the position corruption is five times the
quantity being controlled, and since evaluation runs with `enable_corruption = False` the noise buys
no robustness that is ever measured.

**Result**: seed A `0.112710`, seed B `0.112951`, seed C `0.112883` → **mean `0.112848`, s.e. `0.000072`**.
Against the incumbent mean `0.112844` with s.e. `0.000098`, the difference is `+0.000004` — four
parts in a hundred thousand, far inside the noise: **tie**. Every sub-metric matches the incumbent
to three decimals. The observation noise was neither helping nor hurting.

**Video** (`videos/iter_17_tie.mp4`): identical to the incumbent.

**Status**: `tie`. The incumbent (iteration 12, `0aa21d9`, mean `0.112844`) stands. This is the
**fifth consecutive iteration with no new best** (13 tie, 14 discard, 15 discard, 16 discard,
17 tie), so the stop condition in PROGRAM.md §10 is met and the search halts here.

---

# Convergence summary

**Final controller**: iteration 12, commit `0aa21d9`, `val_track_score = 0.112844` (s.e. `0.000098`;
per-seed `0.112689 / 0.112816 / 0.113026`). The baseline scored `0.668291`, so the search reduced
the selection metric by **83%**, and `success_rate` went from `0.190` to `1.000` — every held pose
in the validation batch is now reached within the threshold, on every seed.

**Held-out test** (`test.py`, `TEST_SEED = 24601`, 2048 envs, run once at the end and never used to
decide anything): `test_track_rmse = 0.088817`, `test_hold_rmse = 0.097385`,
`test_settle_time = 0.0147 s`, `test_success = 1.000`. The held-out numbers are marginally *better*
than the validation ones (`0.090767` / `0.100139`), so nothing was overfitted to the validation seed.

### What the final controller is

`model.py`: PD servo `KP = 2.0`, `KD = 0.02`, `HAND_ACTION_SCALE = 1.0`; the six baseline
observations unchanged; reward = `track_pos` Gaussian with **`std = 0.35`** at `+1.0`,
**`track_reach` L1 at `-1.0`**, `action_rate` at `-0.001`, `track_vel` inactive.
`train.py`: **`gamma = 0.95`**, **`desired_kl = 0.06`**, everything else as the baseline.

Five edits in total. Three of them carry the result.

### What actually mattered

| iteration | change | mean | Δ |
|---|---|---|---|
| 0 | baseline | 0.668291 | — |
| 1 | L1 `track_reach` at `-1.0` | 0.536195 | `-0.132` |
| 2 | `gamma` 0.99 → 0.95 | 0.388018 | `-0.148` |
| 3 | `desired_kl` 0.01 → 0.03 | 0.201761 | `-0.186` |
| 6 | `desired_kl` 0.03 → 0.06 | 0.166838 | `-0.035` |
| 9 | kernel `std` 0.15 → 0.35 | 0.112927 | `-0.054` |
| 12 | `HAND_KD` 0.1 → 0.02 | 0.112844 | `-0.0001` |

Two themes explain every win and every loss.

**The reward has to be alive at the error scale the policy actually operates at.** The baseline's
Gaussian kernel (`std = 0.15`) was flat past ~0.3 rad against poses demanding 1.5 rad, so the policy
parked at the centroid of the pose set and could not be moved. Switching on the L1 term (iteration
1) gave the far field a gradient; widening the kernel to `0.35` (iteration 9) restored the near
field, which had *also* been dead because the exploration dither is ~0.5 rad wide. Those two edits
are worth `-0.19` between them, and iteration 9 alone took `success_rate` from `0.62` to `1.00`.

**For most of the search the binding constraint was the frozen 400-iteration budget, not the
controller.** `gamma = 0.99` was spending value estimates on ~100 steps of a future dominated by an
unobservable random pose permutation, and `desired_kl = 0.01` was capping how far the policy could
move per iteration. Fixing those two (iterations 2, 3, 6) is worth `-0.37`, more than half the total
gain, without touching the controller at all. The symmetric lesson is in the failures: iterations 4
(51 extra observation dimensions) and 5 (an extra reward objective) both made the learning problem
harder inside that same budget and both lost, and iteration 16 showed the *same* lookahead idea was
harmless once the runs converged — just too small to matter by then.

### Why it stopped where it did

From iteration 9 onward the error budget is fully explained and mostly untouchable. Splitting the
episode into its three regimes:

| window | steps | RMSE (rad) | velocity (rad/s) |
|---|---|---|---|
| episode start (reach the first pose from a random posture) | 18 | `0.273` | `3.89` |
| min-jerk transitions | 72 | `0.072` | `3.61` |
| post-move holds | 108 | `0.002` | `0.03` |

The holds are solved — the hand is motionless and on target to 2 milliradians. About 78% of
`track_rmse²` and essentially all of `hold_vel_rmse` come from the 18-step episode-start window,
where the hand must cross up to 1.5 rad from a standing start; measured accelerations there are
~410 rad/s², i.e. the frozen 2.5 N·m actuator limit, and the crossing takes the ~0.12 s that a
bang-bang move under that limit requires. Most of the remainder is ~1/3 of a control step of lag at
the frozen 50 Hz. Nine configurations spanning both PD gains, the action scale, the kernel width,
`desired_kl` and an extra reward term all land `track_rmse` between `0.0906` and `0.0913`. That is a
floor set by the task definition, and it is not reachable from `model.py` or `train.py`.

### If the search were continued

The honest expectation is a further 1–2%, not more. The two ideas with any remaining basis are
(i) iteration 16's one-step reference delta, which produced the lowest `track_rmse` of the search
(`0.090635`) and lost only on a `hold_vel_rmse` drift — retrying it together with something that
holds the velocity term down could net out positive; and (ii) a phase-weighted reward that
concentrates on the episode-start window, which carries 78% of the metric but only 9% of the
reward's time weight. Both are worth roughly one part in a thousand of the score, against the 83%
already taken.
