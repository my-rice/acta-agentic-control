# Cartpole Swing-Up Search Journal — `cartpole_tuning/exp01`

Task: tune the MPPI controller in `model.py` to maximize `val_success_rate` on the
20 validation ICs, subject to the hard real-time gate (`val_feasible`, mean plan
time <= 20 ms). Ties break on `val_mean_cost`, then `val_time_to_upright`.

Iterations start at 0 (the untouched baseline). Every entry states what changed,
the hypothesis, the measured result, what the video shows, and the keep/discard
decision.

---

## Iteration 0 — baseline (no change)

**Changed:** nothing. `model.py` exactly as the branch starts: MPPI with
`horizon=40` (0.8 s), `n_samples=256`, `temperature=0.5`, `noise_sigma=1.0`, and a
quadratic cost with `w_angle=10`, `w_cart=1`, `w_velocity=0.1`, `w_control=0.01`.

**Why:** a reference point for every later candidate.

**Result:** `val_success_rate = 0.4500`, `val_feasible = True`,
`val_mean_cost = 13.7759`, `val_time_to_upright = 8.1640`,
`val_plan_time_ms = 9.953` of a 20 ms budget. Note the large headroom: the
baseline uses under half the real-time budget, so there is room to buy quality
with compute.

**What the video shows:** all three recorded ICs swing the pole up quickly, in a
couple of pumps that run the cart the full length of the rail. ICs 0 and 1 then
hold upright near centre and succeed. IC 2 catches the pole upright but the cart
keeps sliding right and parks against the rail limit at 1.61 m, holding the pole
balanced far off centre — a success by angle, a failure by cart bound.

**Diagnostic (all 20 validation ICs, scratch run):** every IC reaches upright
within 1.6–2.4 s, so swing-up is not the bottleneck at all. Of the 11 failures, 6
are pure cart runaway (the settle-window cart bound is satisfied 0 % of the time,
final cart 0.78–1.80 m) and 4 more hold the cart fine but break the `0.05 rad`
angle bound for part of the settle window (up_frac 0.87–0.96), i.e. residual
jitter around upright. `max|cart|` is ~1.84 m on every IC: the swing-up itself
needs the whole rail, so a fix must not simply forbid large cart excursions.

**Kept as the reference.** The search should target the stabilization phase, not
swing-up: kill the post-catch jitter and bring the cart back to centre. First
suspicion is the MPPI weighting itself — with costs summed over 40 steps the
sample cost spread is far larger than `temperature=0.5`, so the softmax collapses
onto the single best sample and the controller behaves like noisy greedy shooting
instead of a path-integral average.

---

## Iteration 1 — normalize the softmax temperature by the cost spread (discard)

**Changed:** in `MPPIController.plan`, the path-integral weighting went from an
absolute temperature, `exp(-(cost - min) / lambda)` with `lambda = 0.5`, to a
temperature scaled by the spread of the sample costs,
`exp(-(cost - min) / (0.5 * costs.std()))`. `PARAMS["temperature"]` now means "a
fraction of the sample cost spread" rather than an absolute cost unit.

**Why:** the rollout cost is summed over 40 horizon steps, so sample costs differ
by tens to hundreds while `lambda = 0.5` is tiny in comparison. The exponential
therefore collapses onto the single lowest-cost sample and the MPPI update becomes
noisy greedy shooting: no averaging over samples, so the applied control inherits
the sampling noise. That was the suspected source of the residual angle jitter
that broke the `0.05 rad` bound on 4 ICs.

**Result:** `val_success_rate = 0.1000` (down from 0.4500), `val_feasible = True`,
`val_mean_cost = 11.9186` (down from 13.7759), `val_time_to_upright = 7.2130`
(down from 8.1640), `val_plan_time_ms = 10.360`. Discarded on the headline metric
despite both tie-breakers improving.

**What the video shows:** the jitter hypothesis was right and the fix worked — the
pole is now held far more precisely than in the baseline, ending at 0.001, 0.007
and 0.013 rad on the three recorded ICs (baseline: 0.009, 0.006, 0.089). But all
three now fail on the cart: it ends at 1.10, 0.56 and 0.65 m, i.e. even IC 0 and
IC 1, which the baseline solved, now balance the pole calmly while parked off
centre. The averaged control is smooth but too timid to drive the cart home.

**Discarded**, and the repository restored to the iteration-0 code. The result is
still the most useful information so far: angle regulation and cart regulation are
separable problems here, the smoothed regime solves the first outright, and what
is missing in both regimes is a controller cost that actually values returning the
cart to centre once the pole is caught. Next: strengthen cart regulation in
`stage_cost`, gated on being near upright so the full-rail swing-up pumping is not
penalized, starting from the iteration-0 baseline. If that recovers the runaway
ICs, re-apply this temperature normalization on top of it.

---

## Iteration 2 — near-upright gated cart regulation (keep)

**Changed:** `stage_cost` gained a state-dependent gate
`near = exp(-(angle / near_width)^2)` with `near_width = 0.4` rad, and the cart
terms now ride on it: the cart-position weight becomes
`w_cart + w_cart_near * near` with `w_cart_near = 20`, and a new cart-velocity
damping term `w_cart_vel_near * near * cart_vel^2` with `w_cart_vel_near = 2` was
added. Starting point was the iteration-0 baseline (absolute temperature restored).

**Why:** iteration 0 and iteration 1 together showed the failures are cart
runaway, not swing-up. A flat increase in `w_cart` would fight the swing-up, which
provably needs the full rail (`max|cart| ~ 1.84` m on every IC). Gating the cart
cost on being near upright makes sitting off-centre expensive exactly in the phase
where the metric cares about it, while pumping is left alone. The gate is also
self-limiting: it vanishes as the pole falls, so the cart term can never bribe the
controller into dropping the pole to race back to centre.

**Result:** `val_success_rate = 0.7000` (up from 0.4500), `val_feasible = True`,
`val_mean_cost = 12.7649` (down from 13.7759), `val_time_to_upright = 6.5140`
(down from 8.1640), `val_plan_time_ms = 10.321`. An improvement on the headline
metric and on both tie-breakers simultaneously.

**What the video shows:** a clear behavioural change. All three recorded ICs now
swing up and then actively drive the cart back to the middle of the rail, finishing
at 0.014, 0.001 and 0.022 m from centre — including IC 2, which in the baseline
parked against the rail limit at 1.61 m. The pole is caught and held while the
cart slides home underneath it, which is exactly the intended maneuver.

**Kept.** New best commit. The remaining 6 failures are most likely the jitter
family that iteration 1 fixed so cleanly, so the obvious next step is to re-apply
the cost-spread-normalized temperature on top of this cost, which iteration 1
showed produces much tighter angle holding.

---

## Iteration 3 — spread-normalized temperature on top of the gated cost (discard)

**Changed:** re-applied iteration 1's weighting change, `exp(-(cost - min) /
(0.5 * costs.std()))`, this time on top of the kept iteration-2 cost. Only that one
line group differs from the best kept commit.

**Why:** iteration 1 showed spread-normalized weighting holds the angle an order of
magnitude tighter than the baseline, and iteration 2 supplied the cart-centring
incentive that iteration 1 lacked. The hypothesis was that the two fixes are
complementary and would together clear both failure families.

**Result:** `val_success_rate = 0.0000`, `val_feasible = True`,
`val_mean_cost = 17.3837` (worse than the 12.7649 best), `val_time_to_upright =
9.8680`, `val_plan_time_ms = 10.046`. The worst result of the search so far.

**What the video shows:** the controller is now visibly weak rather than smooth.
The pole is never really held: the three recorded ICs end at 0.231, 0.518 and
1.092 rad, with the cart wandering to 0.55, 1.24 and 0.83 m. The pole flops around
near the top instead of being caught.

**Discarded**, and `model.py` reset to the iteration-2 commit. The interpretation is
that the two changes are not complementary but interacting through the cost scale:
the gated cart cost widens the sample cost spread substantially, so `0.5 * std` is a
much larger effective lambda than in iteration 1. The weights go nearly uniform, the
update `sum(w * eps)` averages toward zero, and the nominal plan barely moves — an
almost passive controller. That says the normalization idea is not wrong, but the
`0.5` fraction is far too large once the cost includes the gate. Next: keep the
normalization and cut the fraction by an order of magnitude, to `temperature = 0.05`,
which should restore a selective-but-not-degenerate average.

---

## Iteration 4 — CEM elite averaging instead of the softmax (discard)

**Diagnostic first (best-kept iteration-2 controller):** the 6 remaining failures
are no longer cart runaway. The cart bound is satisfied 94–100 % of the settle
window on ICs 3, 13 and 14, so the gate fixed centring. What breaks now is the
angle: ICs 3, 13 and 14 hold the pole to 0.001–0.017 rad at the end but dip out of
the `0.05 rad` band earlier in the settle window, and on ICs 7 and 8 the pole is
caught and then **lost late**, ending at 0.733 and 0.653 rad. So the remaining
problem is stabilization robustness around upright.

**Changed:** the MPPI update no longer softmax-weights all samples. Samples are
ranked by cost and the nominal plan is updated with the plain mean of the noise of
the best `elite_frac = 0.1` of them (`argpartition`, 25 of 256). `PARAMS`
lost `temperature` and gained `elite_frac`.

**Why:** two iterations had now failed on the same mechanism — the softmax's
sensitivity to the absolute cost scale. An absolute lambda collapses onto the single
best sample (decisive but noisy, hence chatter), a spread-normalized lambda goes
nearly uniform (the update averages to zero, hence a passive controller). Rank-based
elite selection is scale-free by construction: it always averages exactly 25 samples,
so it should be both selective and much less noisy than the single-best pick.

**Result:** `val_success_rate = 0.2000` (best kept: 0.7000), `val_feasible = True`,
`val_mean_cost = 15.5873`, `val_time_to_upright = 9.0640`,
`val_plan_time_ms = 9.970`. Discarded.

**What the video shows:** the same sluggishness as iteration 3, in milder form. ICs
0 and 1 hold the pole tidily (0.014 and 0.016 rad) but IC 1 drifts to 0.286 m and IC
2 loses the pole completely, ending at 2.944 rad with the cart at 1.50 m — it swings
up, fails to catch, and gives up.

**Discarded**, `model.py` reset to iteration 2. Three iterations now agree on one
mechanism, which is the real finding: *any* averaging of the plan update shrinks its
magnitude, because averaging N zero-mean noise vectors shrinks the step by ~sqrt(N),
and with only one update per control step the controller cannot then move its plan
fast enough to catch the pole. Decisiveness, not smoothness, is what the single-shot
update needs. So the chatter has to be removed from the *noise* rather than from the
*update*: next, sample time-correlated (smoothed) control noise instead of white
noise, which keeps the greedy update's full step size while making the sequences it
picks from smooth.

---

## Iteration 5 — time-correlated (AR(1)) exploration noise (discard)

**Changed:** the exploration noise is drawn as an AR(1) sequence along the horizon,
`e[t] = beta * e[t-1] + sqrt(1 - beta^2) * w[t]` with `noise_beta = 0.7`, in a new
`MPPIController._correlated_noise` helper. The normalization keeps the marginal std
at `noise_sigma`, so only the temporal smoothness of the samples changes, not their
magnitude. The greedy softmax update from iteration 2 is untouched.

**Why:** iterations 3 and 4 established that smoothing the *update* is fatal, because
averaging zero-mean noise shrinks the plan step and the controller becomes too slow
to catch the pole. This change instead removes the chatter from the *noise*: with
white noise every sampled sequence jitters at 50 Hz, so the greedy pick applies a
fresh Gaussian draw each step and shakes the pole. Correlated samples are sequences
the plant can actually track, and the update keeps its full step size.

**Result:** `val_success_rate = 0.5500` (best kept: 0.7000), `val_feasible = True`,
`val_mean_cost = 13.2286`, `val_time_to_upright = 7.5690`,
`val_plan_time_ms = 10.630`. Better than the baseline but below the best kept, so
discarded.

**What the video shows:** the smoothest motion of the search so far, and the final
states are excellent on all three ICs — 0.017, 0.007 and 0.001 rad, cart within
0.19 m. IC 2 nevertheless scores a failure, which means it left one of the bands
earlier in the settle window and recovered: end-state quality is not the problem,
transient excursions during the 2 s window are.

**Discarded**, reset to iteration 2. Taken together, iterations 3–5 say something
consistent: within this single-update-per-step MPPI, anything that makes the
controller smoother costs it the aggressiveness it needs, and the sampling-based
controller is simply not a precise regulator near upright. It is, however, a
completely reliable swing-up: every IC in every configuration reaches upright inside
2.4 s. That asymmetry argues for the structural change PROGRAM.md suggests —
keep MPPI for the swing-up and hand over to a proper linear feedback stabilizer once
the pole is caught, instead of continuing to reshape the sampler.
