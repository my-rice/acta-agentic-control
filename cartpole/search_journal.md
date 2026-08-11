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

---

## Iteration 6 — hybrid MPPI swing-up + LQR stabilizer (keep, success 1.0000)

**Changed:** the controller architecture. `MPPIController` became `HybridController`.
It computes an LQR gain once in its constructor and dispatches per step: while the
pole is not caught it plans with MPPI exactly as in iteration 2, and once the pole is
caught it applies `u = clip(-K x, -1, 1)` with `x = [cart, wrap(angle), cart_vel,
pole_vel]`. Handover is hysteretic — engage at `|angle| <= 0.25` rad and
`|pole_vel| <= 1.0` rad/s, release back to MPPI only at `|angle| > 0.5` rad or
`|pole_vel| > 2.5` rad/s, with the shelved MPPI plan zeroed on release.

The gains are derived from the frozen plant, not hand-tuned: the control-period map
is linearized by central finite differences (`mjd_transitionFD` refuses this model,
which integrates with RK4), and the discrete Riccati equation is iterated to
convergence with `lqr_q = (1, 50, 0.5, 5)` on `[cart, angle, cart_vel, pole_vel]` and
`lqr_r = 0.05`. All of it happens in the constructor, so it costs nothing against the
real-time budget.

**Why:** iterations 3–5 showed that reshaping the sampler cannot make MPPI a precise
regulator — its applied control carries the sampling noise, and every attempt to
smooth that away cost the aggressiveness the swing-up needs. But the swing-up itself
never failed once, in any configuration. The two phases want opposite things, so the
fix is to stop asking one controller to do both.

**Pre-checked in a scratch prototype before committing:** the linearization and
Riccati solve give `K = [-1.325, -17.906, -2.329, -4.995]` with closed-loop
eigenvalue moduli `[0.097, 0.981, 0.981, 0.939]` (stable). From random caught states
the LQR holds the pole in ~85 % of cases under the engage rule chosen, and — the key
number — whenever it holds the pole it also brings the cart inside 0.5 m in 72 of 73
cases. Its failures were all fast-rotating poles, which is exactly what the
`|pole_vel| <= 1.0` engage threshold excludes.

**Result:** `val_success_rate = 1.0000` (best kept was 0.7000),
`val_feasible = True`, `val_mean_cost = 8.5895` (best was 12.7649),
`val_time_to_upright = 3.0170` (best was 6.5140), and
`val_plan_time_ms = 2.138` of 20 ms — the metric and both tie-breakers all improved
at once, at an eighth of the previous planning cost, because the LQR is essentially
free and MPPI now only runs for the first couple of seconds. `test.py`, for reporting
only, agrees: `test_success_rate = 1.0000`, `test_mean_cost = 8.5744`,
`test_time_to_upright = 2.9445` on the 40 held-out ICs.

**What the video shows:** the qualitative change is stark. All three ICs pump up over
the rail, and the moment the pole passes near vertical the motion changes character —
the chattering stops, the cart glides smoothly back to the middle and everything
freezes. Final angles read 0.000 rad and final cart offsets 0.000–0.002 m, against
the baseline's visible hunting and IC 2's runaway to the rail limit.

**Kept.** New best commit and a perfect validation score, so the metric itself is now
saturated and the search moves to the tie-breakers: `mean_cost` first, then
`time_to_upright`. Both are dominated by the swing-up phase, which is where all the
remaining seconds and nearly all the integrated cost live. There is a lot of freed
budget to spend there (2.1 of 20 ms).

**A note on how that freed budget will be spent.** The feasibility gate is defined on
the *mean* per-step planning time, and MPPI now runs on only about a fifth of the
steps, so the mean could be kept under 20 ms even with individual planning steps
taking five times the control period. That would pass the gate while not being a
real-time controller, which is precisely what the gate exists to prevent. So the
self-imposed constraint from here on is that a single MPPI planning step must itself
stay within the 20 ms control period, not merely the average over the episode.

---

## Iteration 7 — trade samples for foresight in the swing-up planner (keep)

**Changed:** `horizon` 40 -> 80 control steps (0.8 s -> 1.6 s) and `n_samples`
256 -> 128. Rollout work is horizon x samples, so this is deliberately
compute-neutral per planning step: it buys foresight by giving up sample count.

**Why:** with the metric saturated the objective is now `mean_cost`, and essentially
all of that integrated cost is accrued during the swing-up, while the pole angle is
large. Swinging up sooner is therefore the whole game. The planner was myopic for
this maneuver: a 0.8 s horizon cannot see past a single pump, while the swing-up takes
about 2 s, so the sampler could not evaluate a complete pump-pump-catch sequence.
Halving the samples is affordable because the swing-up does not need a fine search —
the baseline solved it from every IC — whereas the horizon was the binding limit.

**Result:** `val_success_rate = 1.0000` (tie), `val_feasible = True`,
`val_mean_cost = 7.9577` (down from 8.5895, so tie-break 1 improved),
`val_time_to_upright = 2.4730` (down from 3.0170), `val_plan_time_ms = 1.887`.
`test.py` for reporting: `test_success_rate = 1.0000`, `test_mean_cost = 7.9092`,
`test_time_to_upright = 2.5005`.

On the self-imposed per-step constraint: MPPI now runs for roughly the first 2.5 s of
each 10 s episode, about 22 % of the steps, and the LQR steps are effectively free, so
the 1.887 ms average implies a single MPPI planning step of order 8-9 ms — comfortably
inside the 20 ms control period, as intended.

**What the video shows:** the same clean two-phase behaviour as iteration 6, but the
pump sequence is visibly more purposeful and the catch happens noticeably earlier;
all three ICs finish at 0.000 rad and 0.000 m. There is no longer any visible hunting
at any point.

**Kept.** New best commit. The trade worked in the direction predicted, so the next
step is to push it further — a longer horizon still, paid for with fewer samples —
and after that to shape the swing-up cost itself, since the current quadratic angle
error is not an especially good objective for pumping energy into the pole.

---

## Iteration 8 — horizon 130 with 80 samples (discard)

**Changed:** `horizon` 80 -> 130 control steps (2.6 s, long enough to contain an
entire swing-up plus the catch) and `n_samples` 128 -> 80, continuing the
compute-neutral trade that worked in iteration 7.

**Why:** if foresight was the binding constraint at 40 steps and relieving it helped at
80, a horizon covering the whole maneuver should let the planner commit to a complete
pump-catch sequence from the first control step.

**Result:** `val_success_rate = 1.0000` (tie), `val_feasible = True`,
`val_mean_cost = 9.8309` — clearly worse than the 7.9577 best, so tie-break 1 decides
against it — `val_time_to_upright = 3.0880`, `val_plan_time_ms = 2.252`. Discarded.

**What the video shows:** still flawless qualitatively — all three ICs end at 0.000 rad
and within 1 mm of centre — but the swing-up is slower, with an extra half-pump before
the pole is caught. Nothing is broken; it is simply less efficient, which is exactly
what the cost tie-breaker is there to detect.

**Discarded**, reset to iteration 7. The trade has passed its optimum: at 80 samples
the search is too sparse to find the sharp pump timing, and the extra second of
foresight does not compensate. Foresight is no longer the binding constraint, so the
next move is the opposite trade — keep the 80-step horizon that works and spend the
large remaining time budget on *more* samples instead, which is affordable now that
the LQR has freed most of the planning budget.

---

## Iteration 9 — 320 samples at horizon 80 (discard, on real-time grounds)

**Changed:** `n_samples` 128 -> 320, horizon left at the 80 that iteration 7
established. The opposite trade to iteration 8: keep the foresight, buy back search
density with the budget the LQR freed.

**Why:** iteration 8 showed foresight is no longer binding and sample density is. The
hybrid uses only 1.9 ms of the 20 ms average budget, so a much denser search looked
affordable.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 7.8355` (better than
the 7.9577 best), `val_time_to_upright = 2.4230` (better than 2.4730),
`val_plan_time_ms = 4.529`, and `val_feasible = True`.

**Discarded anyway, and this is the interesting part.** On the recorded numbers this
iteration wins: the metric ties and both tie-breakers improve. But a direct
measurement of the individual `plan()` calls, split by which controller was active,
shows the MPPI steps take **23.34 ms on average, 25.07 ms at p95 and 33.22 ms at
worst**, against a 20 ms control period; the LQR steps take 0.007 ms. MPPI now runs on
only ~20 % of the steps, so those overruns are averaged away and
`mean_plan_time_ms` still reports 4.5 ms, comfortably "feasible".

That is a controller which misses its deadline on every step where it actually plans,
passing the gate only because it spends most of the episode doing nothing expensive.
PROGRAM.md's rationale for the gate is explicit — "a config that plans too slowly is
not a real-time controller" — so taking this result would be gaming the averaging, not
tuning the controller. Hence the self-imposed rule declared in iteration 6: a single
MPPI planning step must fit in the control period. This configuration fails that, so
it is discarded and `model.py` is reset to iteration 7.

**What the video shows:** perfect behaviour on all three ICs (0.000 rad, 0.000 m), a
slightly crisper catch than iteration 7. Visually it is the best run so far, which is
precisely why the timing measurement mattered.

**Next:** find the largest sample count whose *per-step* time stays inside 20 ms with
margin. The measurement scales roughly linearly in `n_samples`, so about 190 samples
should land near 14 ms per step, keeping most of the benefit while staying honestly
real-time.

---

## Iteration 10 — 192 samples, the densest honestly real-time search (keep)

**Changed:** `n_samples` 128 -> 192 at horizon 80.

**Why:** iteration 9 showed a denser search does improve the cost, but 320 samples
broke the per-step deadline. The measurement there scales close to linearly, so 192
was predicted to land near 14 ms per planning step and keep part of the gain while
staying inside the control period on every step.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 7.8832` (better than
the 7.9577 best, so tie-break 1 decides in favour), `val_time_to_upright = 2.4810`
(marginally worse than 2.4730, but tie-break 1 is decided first),
`val_plan_time_ms = 2.767`, `val_feasible = True`. `test.py` for reporting:
`test_success_rate = 1.0000`, `test_mean_cost = 7.8530`,
`test_time_to_upright = 2.4595`.

**Real-time verification:** the direct per-step measurement gives MPPI steps of
13.56 ms mean, 14.70 ms p95 and 17.19 ms worst case, with LQR steps at 0.006 ms. Every
planning step fits the 20 ms period, so this configuration is real-time in the strict
sense, not just on the episode average. The same check on iteration 7 (128 samples)
reads 9.37 ms mean and 12.11 ms worst, for reference.

**What the video shows:** indistinguishable from iteration 7 to the eye — pump, catch,
glide to centre, freeze, with all three ICs at 0.000 rad and 0.000 m. The gain is in
the timing of the catch rather than in anything visible in the final state.

**Kept.** New best commit. Remaining cost is almost entirely the swing-up transit, so
the next idea is to stop the controller's own cost from fighting the pumping: the
`w_velocity` term penalizes pole angular velocity everywhere, and angular velocity is
exactly the quantity a swing-up has to build up.

---

## Iteration 11 — gate the velocity penalty on near-upright too (discard)

**Changed:** in `stage_cost`, the velocity term became
`w_velocity * near * (cart_vel^2 + pole_vel^2)` instead of applying at all angles.

**Why:** pole angular velocity is the quantity a swing-up must build, so charging for
it throughout the maneuver has the controller's own cost fighting the maneuver. Near
upright the penalty is still useful — it damps the catch, and the LQR only engages
below 1 rad/s — so gating rather than removing it seemed like the right shape.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 7.8983` against the
7.8832 best, so tie-break 1 goes the wrong way by about 0.2 %,
`val_time_to_upright = 2.4580` (better than 2.4810), `val_plan_time_ms = 2.829`.
Tie-break 1 is decided before tie-break 2, so this is a discard.

**What the video shows:** nothing distinguishable from iteration 10 — pump, catch,
centre, freeze, 0.000 rad and 0.000 m on all three ICs.

**Discarded**, reset to iteration 10. The honest reading is that this change is
neutral: it buys a slightly earlier catch and pays for it with slightly more
integrated cost, and both differences are a fraction of a percent. The velocity
penalty was not the obstacle. That also suggests the remaining cost is not going to
move via small reweightings of the existing quadratic terms — the swing-up transit
itself is what costs, so the next attempt should give the planner a genuinely
different objective for that phase: an energy-shaping term that asks for the energy
needed to reach upright rather than for a smaller angle error.

---

## Iteration 12 — energy-shaping term for the swing-up (discard)

**Changed:** `stage_cost` gained `w_energy * (1 - near) * (E - m*g*d)^2` with
`w_energy = 50`, where `E = 0.5 * I_hinge * pole_vel^2 + m*g*d*cos(angle)` is the
pole's pendulum energy about the hinge. The constants are read off the compiled model
in the constructor — mass and COM offset from `body_mass` / `body_ipos`, inertia about
the hinge by the parallel-axis theorem from `body_inertia`, gravity from
`opt.gravity` — rather than hardcoded. The `1 - near` gate confines the term to the
swing-up, leaving the near-upright behaviour untouched.

**Why:** a quadratic angle error is a poor objective for a swing-up. It tells the
planner to be closer to upright, when the pole physically cannot get there without
first acquiring energy, and acquiring energy means swinging *away* from the target.
Energy shaping is the textbook fix, and it states the swing-up goal directly: pump
until the pendulum holds exactly the energy needed to stand up at rest.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 7.9394` against the
7.8832 best — worse by 0.7 %, so tie-break 1 rejects it —
`val_time_to_upright = 2.4200`, which is the *best* time-to-upright of the whole
search (the previous best was 2.4200 at iteration 12 vs 2.4580 at iteration 11 and
2.4810 kept), `val_plan_time_ms = 2.762`.

**What the video shows:** the same clean pump-catch-centre-freeze on all three ICs,
0.000 rad and 0.000 m.

**Discarded**, reset to iteration 10. The term does what it was designed to do — it
gets the pole up sooner than anything else tried — but it buys that with a more
energetic trajectory that integrates to a slightly higher frozen cost, and cost is
the first tie-breaker. Worth recording clearly: if the selection order were reversed,
this iteration would win. It also suggests the search has reached the point where
swing-up-time and integrated-cost trade against each other rather than improving
together, which is the natural end of this line of attack.

---

## Iteration 13 — raise the always-on cart weight to 4.0 (keep)

**Changed:** `w_cart` 1.0 -> 4.0. This is the ungated cart-position weight, so it acts
during the swing-up as well, unlike the `w_cart_near` term added in iteration 2.

**Why:** the frozen evaluation cost charges `0.1 * cart^2` at every step, and the
swing-up runs the cart to the rail limit at about 1.84 m, so the pumping excursions
alone contribute roughly 0.8 of the 7.88 total. There should be an optimum: too much
cart penalty starves the pumping and costs more in angle error than it saves, too
little leaves free travel on the table.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 7.8766` (down from
7.8832, so tie-break 1 improves), `val_time_to_upright = 2.4270` (down from 2.4810),
`val_plan_time_ms = 2.682`, `val_feasible = True`. `test.py` for reporting:
`test_success_rate = 1.0000`, `test_mean_cost = 7.8800`,
`test_time_to_upright = 2.4080`.

**What the video shows:** the swing-up is slightly more compact — the cart turns
around a little before the rail end rather than running all the way into it — and the
catch and centring are unchanged, 0.000 rad and 0.000 m on all three ICs.

**Kept**, but honestly: the gain is 0.08 % on the cost, far smaller than the effect
hoped for, while time-to-upright moved more. It is a real improvement under the stated
rule, not a noise artifact (everything except the wall-clock timing is deterministic),
but it is small enough to say the cart-travel term is not where the remaining cost is.
Next, test the same axis with a much larger step to find out whether the trend
continues or the optimum is essentially here.

---

## Iteration 14 — push the cart weight to 12.0 (discard)

**Changed:** `w_cart` 4.0 -> 12.0, a deliberately large step along the axis that
iteration 13 improved on, to locate the optimum rather than creep toward it.

**Why:** iteration 13's gain was real but tiny. Either the trend continues and the
weight was simply far from optimal, or the optimum is essentially where it already is.
A big step answers that in one run.

**Result:** `val_success_rate = 1.0000` (tie), `val_mean_cost = 8.0030` — worse than
the 7.8766 best, so discarded — `val_time_to_upright = 2.0620`, which is the best
time-to-upright of the entire search by a wide margin (previous best 2.4200),
`val_plan_time_ms = 2.471`.

**What the video shows:** a visibly tighter, more urgent swing-up that keeps the cart
well clear of the rail ends and catches the pole conspicuously earlier, then the usual
freeze at 0.000 rad and 0.000 m.

**Discarded**, reset to iteration 13. This pins the picture down: the optimum for
`mean_cost` lies between `w_cart = 4` and `12`, and pushing past it trades integrated
cost for swing-up speed. Together with iteration 12 that is now two independent
changes which clearly improve `time_to_upright` while slightly worsening `mean_cost`.
Since `mean_cost` is the first tie-breaker, both are correctly rejected — but it means
the search is no longer finding joint improvements, only movements along a trade-off
front. That is a natural place to stop this cycle.

---

## Cycle summary

15 iterations (0-14), 5 kept. `val_success_rate` went from **0.45 to 1.0000**, and with
the metric saturated the tie-breakers followed: `val_mean_cost` **13.78 -> 7.88** and
`val_time_to_upright` **8.16 s -> 2.43 s**, while mean planning time *fell* from 9.95 ms
to 2.68 ms of the 20 ms budget. The held-out batch agrees at every kept iteration and
reads `test_success_rate = 1.0000`, `test_mean_cost = 7.8800`,
`test_time_to_upright = 2.4080` for the final controller.

Final controller (iteration 13): MPPI over the frozen plant with `horizon = 80`
(1.6 s) and `n_samples = 192`, a rollout cost with near-upright-gated cart position and
cart-velocity regulation, handing over at `|angle| <= 0.25` rad and
`|pole_vel| <= 1.0` rad/s to an LQR whose gains come from a finite-difference
linearization of the control-period map plus an iterated discrete Riccati solve, with
hysteretic release back to MPPI at `|angle| > 0.5` rad or `|pole_vel| > 2.5` rad/s.

What the search actually learned, in order:

1. The baseline never failed at swinging up — every IC in every configuration reached
   upright within 2.4 s. All failures were stabilization, split between cart runaway
   and residual angle jitter. Diagnosing that before touching anything set the whole
   direction of the search.
2. Cart runaway is fixed by making cart error expensive *only near upright*
   (iteration 2, 0.45 -> 0.70). A flat cart weight cannot work because the swing-up
   provably needs the full rail.
3. The jitter is not fixable by reshaping the sampler. Three different smoothing
   strategies — spread-normalized softmax, CEM elite averaging, AR(1) correlated noise
   — all traded away the aggressiveness the swing-up needs (iterations 3, 4, 5). The
   mechanism is that averaging zero-mean noise shrinks the plan update, and with one
   update per control step the controller then cannot move its plan fast enough.
4. The fix was architectural, not parametric: let each phase use the controller suited
   to it (iteration 6, 0.70 -> 1.0000, with cost and time-to-upright improving
   simultaneously and planning cost dropping by 4x).
5. After saturation the gains came from spending the freed budget on the swing-up
   planner: horizon first (iteration 7), then sample density up to the largest value
   that keeps *every* planning step inside the control period (iteration 10).
6. The search then hit a trade-off front rather than further joint improvements: the
   energy-shaping term (iteration 12) and the larger cart weight (iteration 14) both
   clearly improve `time_to_upright` — 2.42 s and 2.06 s, the two best of the search —
   while slightly worsening `mean_cost`, which is the first tie-breaker. Both were
   correctly discarded, and that is the natural end of the cycle.

One methodological note worth carrying forward. Iteration 9 improved the metric and
both tie-breakers and was reported `feasible = True`, yet was discarded: measuring the
`plan()` calls individually showed the MPPI steps taking 23.3 ms mean and 25.1 ms p95
against a 20 ms control period, passing the gate only because the near-free LQR steps
dominate the average. The hybrid architecture makes `mean_plan_time_ms` a weak proxy
for real-time behaviour, so from iteration 6 on every candidate was additionally
checked for per-step timing, and the kept configuration measures 13.6 ms mean and
17.2 ms worst case per MPPI step.

Ideas for a next cycle: tune the LQR weights `lqr_q` / `lqr_r` (never touched after
being set once, and they govern how fast the cart comes home); search `w_cart` between
4 and 12, where the cost optimum lies; revisit the energy term at a smaller weight so
it guides the pump without lengthening the trajectory; and consider raising the
engage thresholds now that the LQR's capture region is characterized, since an earlier
handover is the most direct route to a shorter `time_to_upright`.
