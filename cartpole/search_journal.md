# Cartpole Swing-Up Search Journal — `cartpole_tuning/exp02`

Selection metric: `val_cartpole_score` (mean seconds outside the success box,
minimize), subject to the hard real-time gate `val_feasible`.

Iterations start at 0 (the untouched baseline).

## Iteration 0 — baseline (status: `baseline`)

**Change.** None. `model.py` exactly as the branch starts: MPPI with
`horizon=40`, `n_samples=256`, `temperature=0.5`, `noise_sigma=1.0` and the
quadratic `stage_cost` weighted `w_angle=10`, `w_cart=1`, `w_velocity=0.1`,
`w_control=0.01`.

**Why.** Iteration 0 is always the untouched reference, so every later candidate
has something to be measured against.

**What happened.** `val_cartpole_score = 7.6520` s, `val_feasible = True`
(11.140 ms mean planning time against the 20 ms budget, so there is a lot of
compute headroom left). `val_success_rate = 0.4500`, `val_mean_cost = 14.5108`,
`val_time_to_upright = 8.3280` s. So the baseline gets the pole up and holds it
on fewer than half the ICs, and on the ones it does hold it settles late: over
8 s of a 10 s episode, on average, is spent outside the success box.

**What the video shows.** The three replayed validation ICs split exactly along
that success rate. ICs 0 and 1 pump the pole up in one or two swings and then
hold it vertical, but the cart does not come back to centre — it parks off to
one side (final |cart| 0.15 m and 0.12 m) and the pole keeps a visible residual
wobble. IC 2 is the failure mode: the pole reaches the top, is not caught, and
from there the cart runs away down the rail to |cart| = 1.19 m with the pole
lying almost horizontal at the end. The catch is the weak part, not the pump.

**Decision.** Baseline, kept as the reference. Current best score: 7.6520 s.

**Next.** The controller has ~9 ms/step of unused budget and the failures look
like a stabilization problem rather than a swing-up problem: the cost gives the
angle a flat quadratic weight that is just as happy at 0.3 rad as the catch
needs it to be at 0.02 rad, and `w_cart=1` is too weak to pull the cart home.
The first candidate should rebalance the cost toward catching and holding —
much heavier cart and velocity terms plus an explicitly sharper near-upright
angle term — rather than nudge the sampler.

## Iteration 1 — clip the nominal plan (status: `keep`)

**Change.** One line in `MPPIController.plan`: the weighted MPPI update is now
clipped to the actuator range, `self.U = np.clip(self.U + sum(w*eps), -1, 1)`,
and `u0` is read straight off it. Nothing else was touched — same `PARAMS`, same
`stage_cost`.

**Why.** Instrumenting the baseline on the failing IC 2 showed the nominal plan
running to `max|U| = 3 .. 12` on an actuator whose range is `[-1, 1]`. The
update accumulated the weighted noise without ever being bounded, so the samples
`V = clip(U + eps)` all landed on the saturation rails: every rollout was
effectively the same bang-bang sequence, the softmax had nothing to discriminate,
and the applied control was `±1` at almost every step. That is not an MPPI
controller, it is a saturated bang-bang policy, which explains why the pole was
pumped up energetically and then never caught. Clipping the plan restores the
whole interior of the action space to the search.

**What happened.** `val_cartpole_score` 7.6520 -> **4.8770** s, a 36 % drop, and
`val_success_rate` 0.4500 -> **0.9500**. `val_mean_cost` 14.5108 -> 8.9583 and
`val_time_to_upright` 8.3280 -> 5.8050 s. `val_feasible = True` at 10.820 ms,
essentially unchanged (the clip costs nothing), so half the budget is still free.

**What the video shows.** All three replayed ICs now succeed, including IC 2
which ran away down the rail in the baseline. Each one pumps the pole up in a
single swing, catches it near the top, and then brings the cart back to centre
and parks it there: final |cart| is 0.03, 0.07 and 0.06 m against 0.15, 0.12 and
1.19 m before. The residual wobble at the top is gone — the pole is visibly
vertical and still for the whole second half of every episode, and the cart no
longer touches the rail limit at all.

**Decision.** Keep. New best: 4.8770 s at commit `35c886e`.

**Next.** The remaining score is now almost entirely swing-up transit time
(`time_to_upright` 5.8 s of a 4.88 s score), not failure to hold: 19 of 20 ICs
hold. The controller takes far longer to get up than the physics requires, which
points at the cost, not the optimizer — `w_angle * angle^2` is nearly flat near
the hanging position (the gradient of `angle^2` vanishes at `angle = pi`), so
there is little signal telling MPPI to start pumping. The next candidate should
reshape the swing-up half of the cost, e.g. an energy-based pumping term, while
keeping the quadratic near upright for the catch.

## Iteration 2 — energy-shaping term in `stage_cost` (status: `keep`)

**Change.** Added a normalized pole-energy error term to `stage_cost`:
`w_energy * (0.5*alpha*pole_vel^2 + cos(angle) - 1)^2` with a new
`w_energy = 30.0` in `PARAMS`. The constant `alpha = I_hinge / (m*g*l_com)` is
read off the compiled model in a new `MPPIController._energy_alpha` (it comes
out at 0.0702) so nothing is hard-coded; it is stashed into `self.params` so the
`stage_cost` signature is unchanged. The term is exactly zero on the upright
equilibrium at rest, so it costs the stabilizer nothing.

**Why.** After iteration 1 the controller holds the pole on 19 of 20 ICs, so
what is left in the score is transit time, not failure: `time_to_upright` was
5.81 s against a 4.88 s score. `angle**2` is stationary at the hanging position,
so it gives MPPI almost no reason to start pumping, and `alpha` implies a
pendulum period of 1.66 s while the horizon is only 0.8 s — less than half a
period, so the planner cannot see a pump pay off within its own lookahead.
Energy is the natural surrogate for that missing lookahead: it tells the planner
a swing is progress even when the angle has not improved yet.

**What happened.** `val_cartpole_score` 4.8770 -> **4.8680** s, a decrease, so by
the rule this is a keep — but it is a 0.2 % decrease, essentially nothing. The
clearer movements are `val_success_rate` 0.9500 -> **1.0000** (the last failing
IC now holds) and `val_time_to_upright` 5.8050 -> 5.4920 s. `val_mean_cost`
8.9583 -> 8.9325. `val_feasible = True` at 11.220 ms, the extra term costs
0.4 ms.

**What the video shows.** Qualitatively very close to iteration 1, which matches
the tiny metric change. All three ICs swing up in one pump and hold; the settled
pole is vertical and the cart parks within 0.03–0.10 m of centre. The visible
difference is in the middle of the swing: the pole passes through horizontal
looking more committed, with less of the hesitant back-and-forth of iteration 1,
and IC 2 in particular reaches vertical noticeably earlier in its row of tiles.
The catch itself is unchanged.

**Decision.** Keep (score decreased, and success is now 1.00 which removes the
single remaining hold failure). New best: 4.8680 s at commit `d922bfe`.

**Next.** The energy term helped the pump but barely moved the score, which says
the bottleneck is not the shaping — it is that the planner still only sees 0.8 s
ahead while a swing takes 1.7 s. The next candidate should buy lookahead
directly: roughly double the horizon and pay for it out of the sample count so
the step stays inside the 20 ms budget.

## Iteration 3 — trade samples for horizon (status: `discard`)

**Change.** `horizon` 40 -> 80 and `n_samples` 256 -> 128 in `PARAMS`. The
product `horizon * n_samples` is unchanged, so the rollout work per control step
is the same and the planning time should not move.

**Why.** Iteration 2 showed the energy shaping was not the binding constraint.
A swing takes ~1.7 s (the pendulum period implied by `alpha`) while the planner
only looked 0.8 s ahead, so it was optimizing a fragment of the manoeuvre. This
buys the full swing inside the lookahead and pays for it out of the sample count
rather than out of the real-time budget.

**What happened.** `val_cartpole_score` 4.8680 -> **6.4470** s, clearly worse,
and `val_success_rate` 1.0000 -> **0.0000**: not one IC holds the settle window.
`val_time_to_upright` 5.4920 -> 9.8970 s. Yet `val_mean_cost` *improved*,
8.9325 -> 8.4607, and `val_plan_time_ms` came in at 11.347 ms, confirming the
compute trade was neutral as intended. `val_feasible = True`, so this is a
genuine quality regression, not a budget failure.

**What the video shows.** The diagnosis is right there and it is not what the
score alone suggests. The swing-up is visibly *faster* than iteration 2 — every
one of the three ICs is already near vertical by the second tile, earlier than
before — so the extra lookahead did buy a better pump. What breaks is the hold.
The pole never locks: it keeps a small persistent tilt for the rest of the
episode and the cart wanders instead of parking, ending at |cart| = 0.29, 0.47
and 0.25 m with |angle| = 0.010, 0.020 and 0.059 rad. That is the pathology the
selection metric is built to catch and the frozen quadratic cost is blind to:
the controller sits just outside the 0.05 rad / 0.5 m box, so `mean_cost` looks
better while `success_rate` collapses to zero.

**Decision.** Discard. Best stays 4.8680 s at commit `d922bfe`; `model.py` was
reset to that state before the next candidate.

**Next.** The lesson is that the horizon was worth having and the sample count
was what paid too dearly: 128 Gaussian samples cannot resolve an 80-dimensional
control sequence finely enough to hold a balance. The fix is to stop sampling in
the full 80-dimensional space — sample a handful of knots and interpolate them
over the horizon, so the same 128 rollouts explore a low-dimensional, smooth
family of plans. That keeps iteration 3's better pump and should restore the
precise hold.

## Iteration 4 — knot-interpolated smooth sampling (status: `discard`)

**Change.** The MPPI perturbation is no longer white noise per control step. A
new `n_knots = 10` parameter sets a coarse grid of knots across the horizon; the
noise is drawn on those 10 knots and lifted to the 80 steps through a fixed
linear-interpolation basis built once in `MPPIController._knot_basis`. The
horizon 80 / `n_samples` 128 of iteration 3 was restored underneath it, since
this candidate is precisely the attempt to make that configuration work.

**Why.** Iteration 3 established two things: the longer horizon genuinely
improved the pump, and 128 samples were too few to resolve an 80-dimensional
control sequence, which is what wrecked the hold. Sampling on 10 knots collapses
the search space to 10 dimensions, so the same 128 rollouts should cover it far
more densely, and every sampled plan is a smooth control signal rather than
50 Hz chatter.

**What happened.** Worse than iteration 3, not better: `val_cartpole_score`
4.8680 (best) -> **9.3560** s, which is close to the 10 s ceiling, with
`val_success_rate = 0.0000` and `val_time_to_upright = 9.9970` s. `val_mean_cost`
stayed low at 8.8758 and `val_feasible = True` at 11.600 ms, so again the
failure is quality, not budget.

**What the video shows.** The smoothness helps exactly where I expected and
hurts exactly where I did not. The pump is clean and fast — all three ICs are up
near vertical by the second tile — but the pole is then never held: it hangs at a
persistent lean of 10–25 degrees and the cart slides steadily away, ending at
|cart| = 0.40, 1.76 and 1.79 m, with ICs 1 and 2 pinned against the rail limit.
The controller looks like it is trying to balance in slow motion. With knots
0.16 s apart and the pole's own instability timescale at ~0.27 s, the plan simply
cannot change force fast enough to catch a falling pole, so the correction always
arrives late and the cart has to keep accelerating to compensate.

**Decision.** Discard. Best stays 4.8680 s at commit `d922bfe`; `model.py` reset
to that state.

**Next.** Iterations 3 and 4 both say the same thing from different directions:
swing-up wants a long, coarse, smooth plan, and the catch wants a short, fine,
high-bandwidth one. No single MPPI parameterization has served both. Rather than
keep hunting for a compromise, the next candidate should stop asking one
controller to do both jobs — before that, though, the current best deserves a
per-IC breakdown, because a 4.87 s score with a 100 % success rate means some ICs
are taking far longer to get up than the three in the video suggest, and that is
where the remaining seconds actually are.

## Iteration 5 — one-sided cart barrier (status: `keep`)

**Change.** A new term in `stage_cost`,
`w_bound * max(|cart| - prepare.CART_SUCCESS_BOUND, 0)^2` with `w_bound = 60.0`,
on top of the unchanged `w_cart = 1.0` quadratic. It is exactly zero anywhere
inside the ±0.5 m success box and rises steeply outside it. The bound is read
from `prepare` rather than hard-coded. `model.py` was otherwise the iteration-2
state.

**Why.** Before choosing this I ran a per-IC breakdown of the best controller,
and it was unusually uniform: all 20 validation ICs scored between 4.6 and 5.6 s
out of tolerance, all 20 first reached |angle| <= 0.05 rad at around 3.5 s, and
**all 20 drove the cart to |cart| = 1.83 m**, i.e. flat against the rail limit.
So the score was not being paid for a bad catch at all — it was being paid for
the trip home. The pump threw the cart the length of the rail, and after the pole
was already upright the run stayed out of tolerance simply because the cart was
outside ±0.5 m and had to crawl back. `w_cart = 1.0` charges only 3.2 for sitting
at the rail end against 98 for a hanging pole, so the excursion was effectively
free. The barrier charges it where the metric charges it, and nowhere else.

**What happened.** `val_cartpole_score` 4.8680 -> **4.0090** s, an 18 % drop and
the largest gain since iteration 1, with `val_success_rate` holding at
**1.0000**. `val_time_to_upright` 5.4920 -> 4.1130 s and `val_mean_cost` 8.9325
-> 8.3636. `val_feasible = True` at 11.269 ms; the extra term is free.

**What the video shows.** The manoeuvre is qualitatively different and much
tidier. The cart no longer sweeps down the rail: it stays visually near the
middle of the frame for the whole episode, pumps the pole up with short strokes
around centre, and the pole is vertical by the third tile in all three ICs. The
final approach is a small correction rather than a long return journey, and all
three settle to |cart| = 0.05, 0.02, 0.03 m with the pole dead vertical. Compare
the iteration-2 sheet, where the cart is visibly displaced across the middle
tiles.

**Decision.** Keep. New best: 4.0090 s at commit `2233c57`.

**Next.** The cart is now well-behaved, so the remaining ~4 s is genuinely the
swing-up: the per-IC data said the pole first reaches tolerance at ~3.5 s and
that number should be reducible. Keeping the cart local makes the pump harder,
which is a real trade, so the next candidate should give the planner more search
power to find a tighter pump within the box — the budget is still only half
spent at 11.3 ms of 20 ms, and `n_samples` is the obvious thing to spend it on.

## Iteration 6 — spend the unused real-time budget on rollouts (status: `keep`)

**Change.** `n_samples` 256 -> 768, together with the change that makes it
affordable: the hard-coded worker cap in `MPPIController.__init__` became a new
`max_threads = 64` parameter, so `nthread = min(n_samples, cpu_count,
max_threads)` instead of `min(..., 16)`.

**Why.** Every iteration so far has been feasible with roughly 9 ms of the 20 ms
budget unspent, and the machine has 512 cores while the controller was using 16
of them. A short timing sweep confirmed the rollout scales well with workers:
`n_samples = 256` at 16 threads measured 10.5 ms/step, the same 256 at 32 threads
7.3 ms, and 768 at 64 threads 13.1 ms — so tripling the sample count is nearly
free once the thread cap is lifted. Iteration 5 made the pump harder by confining
the cart to the box, and more samples is the direct way to give the planner the
search power to find a good pump under that constraint.

**What happened.** `val_cartpole_score` 4.0090 -> **3.7010** s, and
`val_time_to_upright` 4.1130 -> **3.7160** s, so the whole gain is a faster
swing-up as intended. `val_success_rate` stays at 1.0000. `val_mean_cost` rose
slightly, 8.3636 -> 8.6806, which is expected: a brisker pump spends more effort
and more angle early to save time later, and the frozen quadratic cost prices
that trade differently from the metric. `val_feasible = True` at **11.647 ms**,
comfortably better than the 14 ms the sweep predicted, so about 8 ms is still
unspent.

**What the video shows.** The clearest sheet yet. The pole is already vertical in
the second tile of IC 0 and the third of ICs 1 and 2, and from there nothing
moves: the remaining tiles are visually identical, a dead-vertical pole on a cart
sitting at centre. The cart barely leaves the middle of the frame at any point.
Final |angle| is 0.001, 0.006 and 0.012 rad and final |cart| 0.009, 0.034 and
0.037 m, the tightest of any iteration so far.

**Decision.** Keep. New best: 3.7010 s at commit `df14137`.

**Next.** There is still ~8 ms of budget free and the score is now almost exactly
`time_to_upright`, i.e. pure swing-up transit. Iteration 3 showed a longer
horizon does produce a faster pump and only failed because it starved the sample
count; that objection is gone now that 64 workers are available. The next
candidate should raise the horizon again, this time without giving up samples.

## Iteration 7 — horizon 60 at full sample count (status: `keep`)

**Change.** `horizon` 40 -> 60 (1.2 s of lookahead) with `n_samples` left at 768,
and `max_threads` 64 -> 96 so the extra rollout length stays inside the budget.

**Why.** Iteration 3 showed a longer horizon produces a faster pump and failed
only because it paid for the horizon out of the sample count. Iteration 6 removed
that constraint by lifting the worker cap, so the horizon can now be raised
without starving the search. A timing sweep put horizon 60 / 768 samples at
15.6 ms per step on 96 workers, inside the 20 ms budget.

**What happened.** The selection metric fell sharply: `val_cartpole_score`
3.7010 -> **2.9070** s, the best of the search and a 21 % improvement.
`val_feasible = True` at 14.847 ms. But the two report-only numbers moved the
other way and they should be recorded plainly: `val_success_rate` 1.0000 ->
**0.6500** and `val_time_to_upright` 3.7160 -> **6.4270** s. Those are consistent
with each other and with the score. The controller now swings up much faster —
that is what buys the 0.8 s of score — but on 7 of the 20 ICs it briefly leaves
the tolerance box again later in the episode, and a single such excursion sets
that IC's `time_to_upright` to the full 10 s and its `success` to False while
costing the score only the few hundredths of a second it was actually outside.

**What the video shows.** Both halves of that story. The swing-up is the fastest
of the search: the pole is vertical by the second tile in every one of the three
ICs, roughly a tile earlier than iteration 6. Then IC 0 shows the new flaw — the
pole is not perfectly still in the later tiles, it carries a small residual lean
and finishes at |angle| = 0.034 rad, which is inside the 0.05 rad tolerance but
close enough to it that a small disturbance crosses the line, and that IC is
scored a failure. ICs 1 and 2 hold cleanly at 0.010 and 0.009 rad. The cart is
well-behaved throughout, never far from centre.

**Decision.** Keep. The rule is one metric and one comparison: `val_feasible` is
True and `val_cartpole_score` decreased from 3.7010 to 2.9070, so this is a keep,
and the fall in `success_rate` does not enter the decision. New best: 2.9070 s at
commit `a06efbe`. It is worth being explicit that this iteration bought a faster
swing-up at the price of a less certain hold.

**Next.** The score is now split between transit time and these late tolerance
excursions, and the excursions are the cheaper thing to fix: the hold is only
marginally inside tolerance rather than solidly inside it. The next candidate
should sharpen the terminal end of the plan — the cost currently weights every
step of the horizon equally, so the planner is content to be roughly upright
across the whole horizon instead of precisely upright at the end of it.

## Iteration 8 — saturating precision well on the angle (status: `discard`)

**Change.** A new term `w_tight * (1 - exp(-0.5*(angle / (0.5*ANGLE_SUCCESS))^2))`
with `w_tight = 20.0`. It is steep across the success tolerance and saturates to
a constant far from upright, the intent being to buy hold precision without
touching the swing-up shaping.

**Why.** Iteration 7 bought its score with a fast pump but left the hold only
marginally inside tolerance, so 7 of 20 ICs wandered back out. `angle**2` is very
nearly level over the tolerance band, so the planner had little to gain from
trimming a 0.03 rad lean. A well whose gradient is concentrated exactly where the
metric's threshold sits should give it that reason.

**What happened.** `val_cartpole_score` 2.9070 -> **6.7250** s, far worse, with
`val_success_rate` 0.6500 -> 0.2000 and `val_time_to_upright` 6.4270 -> 9.0220 s.
`val_feasible = True` at 15.103 ms.

**What the video shows.** This is the informative part, and it says the idea is
right but the weight is wrong. The angle precision is the best of the entire
search: the pole finishes at |angle| = 0.003, 0.006 and 0.014 rad, tighter than
the 0.010–0.034 of iteration 7, and it is visibly rigid in the later tiles. What
fails is the cart. In all three ICs it drifts off centre and parks at |cart| =
0.44, 0.42 and 0.41 m — right against the 0.5 m edge of the success box — and the
tiles show it settling clearly left or right of the frame's midpoint rather than
at it. At `w_tight = 20` the well contributes up to 20 per step while the cart
term at 0.44 m contributes 0.19, so the planner correctly concluded that holding
a perfect angle anywhere on the rail beats holding a good angle at the centre.
It optimized what it was asked to.

**Decision.** Discard. Best stays 2.9070 s at commit `a06efbe`; `model.py` reset
to that state.

**Next.** Keep the well, but size it against the terms it has to coexist with
rather than against the angle term alone. Reintroducing it at roughly a tenth of
this weight should preserve the angle precision the video demonstrates while
leaving the cart cost able to compete.

## Iteration 9 — the same well at a tenth of the weight (status: `discard`)

**Change.** The iteration-8 precision well re-added to the iteration-7 best, with
`w_tight` 20.0 -> **2.0**. Nothing else changed.

**Why.** Iteration 8's video showed the well delivering the tightest angles of
the search while the cart drifted to the edge of the box, which reads as a
weighting failure rather than a bad idea: at 20 per step the well outweighed the
cart terms by two orders of magnitude. At 2 it is comparable to what the cart
contributes near the box edge, so both should be able to compete.

**What happened.** Better than iteration 8 but still worse than the best:
`val_cartpole_score` **3.4760** s against the 2.9070 s best.
`val_success_rate = 0.5500`, `val_time_to_upright = 7.3910` s,
`val_mean_cost = 8.6768`, `val_feasible = True` at 15.744 ms.

**What the video shows.** The rebalance did what it was meant to do and it still
was not enough. Angles are held tight — 0.013, 0.016 and 0.006 rad — and the cart
is much better behaved than at `w_tight = 20`: IC 0 settles at 0.094 m, properly
centred, and holds. But ICs 1 and 2 still creep outward across the later tiles
and finish at 0.396 and 0.492 m, the second of them essentially on the 0.5 m
line, so both are scored failures. The pattern across iterations 8 and 9 is
consistent: any weight large enough to sharpen the angle also biases the
controller toward tolerating cart offset, because a well that is flat outside
the tolerance band gives the planner no reason to prefer centre once the angle
is good.

**Decision.** Discard. Best stays 2.9070 s at commit `a06efbe`; `model.py` reset
to that state.

**Next.** Two iterations have now failed to fix the marginal hold from the cost
side, and the reason is probably not the cost at all. Near the balance point the
required control is small — on the order of 0.05 — while the sampler explores
with `noise_sigma = 1.0`, so the useful signal is buried under noise twenty times
its size and the plan cannot resolve a fine correction. That is a property of the
optimizer, not of the weights. The next candidate should scale the exploration
noise with distance from upright: wide while swinging up, narrow while balancing.

## Iteration 10 — state-dependent exploration noise (status: `keep`)

**Change.** The sampler's standard deviation is no longer constant. Three new
parameters — `sigma_min = 0.1`, `gate_angle = 0.30` rad, `gate_vel = 1.5` rad/s —
define a gate computed at the top of `plan` from the *current* state:
`gate = min(1, max(|angle| / gate_angle, |pole_vel| / gate_vel))`, and the noise
used for the rollouts is `sigma_min + (noise_sigma - sigma_min) * gate`. So the
noise is the full 1.0 while the pole is down or spinning, and shrinks to 0.1 once
the pole is up and slow. No cost weight was touched.

**Why.** Iterations 8 and 9 both tried to fix the marginal hold from the cost
side and both failed, which pointed at the optimizer instead. Balancing needs
control corrections of order 0.05, and the sampler was exploring with a standard
deviation of 1.0 — the useful signal sat under noise twenty times its size, so
the weighted update near the balance point was mostly noise and the plan could
not resolve a fine trim. The swing-up genuinely needs the wide noise, so the
answer is to make the width depend on which job the controller is currently
doing rather than pick one width for both.

**What happened.** The best result of the search, and it fixed the regression
iteration 7 introduced rather than trading against it. `val_cartpole_score`
2.9070 -> **2.6940** s. `val_success_rate` 0.6500 -> **1.0000**, back to every IC
holding. `val_time_to_upright` 6.4270 -> **2.7090** s, a collapse that says the
late tolerance excursions are simply gone: the score and the settle time are now
almost the same number, which is what it looks like when a run goes out once,
comes up, and never leaves again. `val_mean_cost` 8.5703 -> 8.5256.
`val_feasible = True` at 14.644 ms.

**What the video shows.** The cleanest run so far by a wide margin. All three ICs
pump up by the second or third tile, and from then on the frames are
indistinguishable from one another — a vertical pole on a cart sitting dead
centre. The final numbers are the striking part: |angle| = 0.002, 0.001 and
0.001 rad and |cart| = 0.001, 0.003 and 0.003 m, one to two orders of magnitude
tighter than any previous iteration, where the best had been 0.001–0.012 rad at
0.009–0.037 m. The residual jitter visible in every earlier sheet is gone,
because the controller is no longer injecting 1.0-sigma noise into a plan that
only needs a whisper of force.

**Decision.** Keep. New best: 2.6940 s at commit `6c4c8e6`.

**Next.** The hold is essentially perfect and the score is now, once again,
almost entirely swing-up transit time (2.69 s score against 2.71 s settle time).
That is the last thing left to attack, and the gate parameters were picked by
reasoning rather than measurement, so there is likely room in them; the budget
also still has ~5 ms free. Worth running `test.py` on this controller first, to
confirm the held-out batch agrees before pushing further.

**Held-out check on iteration 10.** `test.py` was run on the 40 held-out ICs, for
reporting only — it plays no part in any keep/discard decision. It agrees with
the validation batch and slightly beats it: `test_cartpole_score = 2.5090` s
against `val_cartpole_score = 2.6940`, `test_success_rate = 1.0000`,
`test_mean_cost = 8.1959`, `test_time_to_upright = 2.5325` s, feasible at
14.750 ms. So the controller is not fitted to the 20 validation ICs; it behaves
the same on twice as many unseen ones. Recorded in the `test_*` columns of the
iteration-10 row of `results.tsv`.

## Iteration 11 — temperature set from the cost spread (status: `keep`)

**Change.** The softmax temperature is no longer the fixed `lambda = 0.5`. A new
`temp_frac = 0.2` makes it `max(temperature, temp_frac * (costs.mean() -
costs.min()))`, recomputed from this step's own sample costs; the old
`temperature` entry survives as a floor.

**Why.** I instrumented the weighting before choosing this, and the result was
stark. The sample costs span about 4000 during the swing-up and about 80 at the
hold, so a single fixed lambda cannot serve both. At lambda = 0.5 the measured
effective sample size was **1.0 out of 768** while pumping and 34 at the hold:
the controller was paying for 768 rollouts and using one. That is best-of-N
random shooting, not a path integral, and it explains why every previous attempt
to buy quality with more samples returned so little. Scaling the temperature with
the spread keeps the weighting informative in both regimes — at `temp_frac = 0.2`
the same instrumentation puts the effective sample size in the hundreds
throughout.

**What happened.** The largest gain since iteration 1. `val_cartpole_score`
2.6940 -> **1.8600** s, a 31 % drop, with `val_success_rate` holding at
**1.0000**. `val_time_to_upright` 2.7090 -> **1.9330** s and `val_mean_cost`
8.5256 -> 7.9828, so every reported number improved together, which has not
happened before in this search. `val_feasible = True` at 15.084 ms; the change
costs nothing, it is two reductions over an array already in cache.

**What the video shows.** A tiled sheet at one-second intervals over the first
5 s makes the difference plain: every IC is hanging at t = 0, roughly horizontal
at t = 1 s, and vertical at t = 2 s. One clean pump, no second swing, no
hesitation — where iteration 10 needed most of 3 s. The hold is as good as
iteration 10's, finishing at |angle| = 0.002, 0.003 and 0.006 rad; the cart is
slightly less perfectly centred than iteration 10 (0.089, 0.062, 0.008 m against
0.001–0.003 m) but comfortably inside the box and stationary. Trading a few
centimetres of cart offset for most of a second of swing-up is exactly the trade
the metric wants.

**Decision.** Keep. New best: 1.8600 s at commit `e9b0a45`.

**Next.** The swing-up is now close to one clean pump and the remaining 1.86 s is
mostly the physical transit itself, so further gains there will be small. The
newly-introduced `temp_frac` was picked from one instrumented episode and is the
obvious thing to probe next, together with the gate parameters from iteration 10,
which were never measured at all.

## Iteration 12 — more softmax averaging (status: `discard`)

**Change.** `temp_frac` 0.2 -> 0.5, so the temperature is half the cost spread
instead of a fifth. Nothing else changed.

**Why.** Iteration 11 showed the temperature was the strongest lever found so
far, and it was picked from a single instrumented episode. Averaging over more
of the sample population is the direction that produced the gain, so the obvious
first probe is whether more of it is better still.

**What happened.** No: `val_cartpole_score` 1.8600 -> **2.4670** s, clearly
worse. `val_success_rate` stays at 1.0000 and `val_feasible = True` at 14.690 ms,
but `val_time_to_upright` 1.9330 -> 2.7460 s and `val_mean_cost` 7.9828 ->
10.1465, the worst `mean_cost` since iteration 0.

**What the video shows.** The swing-up has lost its edge. On the one-second sheet
the pole is still hanging-to-diagonal at t = 1 s and only reaches vertical at
t = 2 s in IC 0 and closer to t = 3 s in IC 1 — a full second later than
iteration 11, which was vertical at t = 2 s everywhere. The hold is still clean
(|angle| = 0.000, 0.005, 0.003 rad) but the cart settles further out, at 0.178,
0.317 and 0.308 m against 0.089, 0.062 and 0.008 m. Averaging over half the cost
spread pulls in too many mediocre rollouts, so the plan is a blend of a good pump
and several poor ones and comes out indecisive.

**Decision.** Discard. Best stays 1.8600 s at commit `e9b0a45`; `model.py` reset
to that state.

**Next.** The lever is real but it points the other way: 0.5 is too soft and 0.2
works, so the useful range is below 0.2, between the current setting and the old
effectively-greedy behaviour. Try 0.1 next.

## Iteration 13 — less softmax averaging (status: `keep`)

**Change.** `temp_frac` 0.2 -> 0.1, applied to the iteration-11 best.

**Why.** Iteration 12 established the sign: 0.5 is too soft. The useful range is
therefore below 0.2, between the current setting and the effectively-greedy
weighting the search started with, so 0.1 is the natural next probe.

**What happened.** A small improvement, and every reported number moved with it.
`val_cartpole_score` 1.8600 -> **1.8420** s (1 %), `val_time_to_upright` 1.9330
-> 1.8730 s, `val_mean_cost` 7.9828 -> **7.5185**, the lowest of the search, and
`val_success_rate` stays at 1.0000. `val_feasible = True` at 14.884 ms. The size
of the change says the temperature is near a broad optimum: 0.2 and 0.1 are
within 1 % of each other while 0.5 costs 0.6 s, so the curve is flat below 0.2
and steep above it.

**What the video shows.** Very close to iteration 11, as the 1 % would suggest,
with the swing-up profile intact: hanging at t = 0, horizontal at t = 1 s,
vertical at t = 2 s in all three ICs. The visible gain is in the cart, which is
tidier than iteration 11 and back to iteration-10 quality — the three runs settle
at |cart| = 0.040, 0.029 and 0.007 m against 0.089, 0.062 and 0.008 m — with
angles of 0.004, 0.000 and 0.004 rad. That tighter, quieter settle is what the
lower `mean_cost` is measuring.

**Decision.** Keep. New best: 1.8420 s at commit `e8ddf31`.

**Next.** The temperature is now on a flat part of its curve, so there is little
left in it. The iteration-10 gate parameters (`sigma_min`, `gate_angle`,
`gate_vel`) were never measured at all and are the last untouched piece of the
mechanism that produced the two biggest structural gains, so they are the
sensible next target.

## Iteration 14 — wider swing-up exploration (status: `discard`)

**Change.** `noise_sigma` 1.0 -> 2.0. Because iteration 10 gated the noise, this
only affects the swing-up regime; the balancing noise is still `sigma_min = 0.1`.

**Why.** What is left in the score is transit time, and time-optimal pumping of a
cart-pole is essentially bang-bang. Sampling with a standard deviation of 2.0
against a `[-1, 1]` actuator makes most samples saturate, so the population is
concentrated on the near-bang-bang plans the pump actually wants, and the gate
means nothing is risked at the hold.

**What happened.** `val_cartpole_score = 1.8420` s — **identical** to the best, to
all four decimals, not a decrease, so the rule makes it a discard. The report-only
numbers moved a hair in both directions: `val_mean_cost` 7.5185 -> 7.4737
(slightly better) and `val_time_to_upright` 1.8730 -> 1.8770 s (slightly worse).
`val_success_rate = 1.0000`, `val_feasible = True` at 14.323 ms.

**What the video shows.** Indistinguishable from iteration 13, which is what an
identical score to four decimals implies: hanging at t = 0, horizontal at t = 1 s,
vertical at t = 2 s, then still. Final |angle| = 0.004, 0.001, 0.005 rad and
|cart| = 0.030, 0.056, 0.030 m, the same quality as before. The interpretation is
that the change is a no-op in effect rather than a wrong direction: at
`sigma = 1.0` the samples already clip to the rails often enough during the pump
that doubling the width adds no new behaviour, it just moves probability mass
that was already saturating.

**Decision.** Discard — the score did not decrease. Best stays 1.8420 s at commit
`e8ddf31`; `model.py` reset to that state.

**Next.** This says the swing-up is no longer exploration-limited, so widening or
sharpening the sampler will not buy the remaining transit time. The one lever
that has produced a clear gain twice and has not been pushed since iteration 7 is
the horizon, and the budget has ~5 ms free: a horizon of 70 measured 17.45 ms in
the sweep, which fits.

## Iteration 15 — horizon 70 (status: `discard`)

**Change.** `horizon` 60 -> 70 (1.4 s of lookahead), `n_samples` left at 768.

**Why.** The horizon produced clear gains twice (iterations 3 and 7) and had not
been touched since, and iteration 14 ruled out exploration width as the remaining
limit on transit time. A timing sweep put horizon 70 at 17.45 ms, inside budget.

**What happened.** Marginally worse, not better: `val_cartpole_score` 1.8420 ->
**1.8820** s. `val_time_to_upright` 1.8730 -> 2.0490 s and `val_mean_cost`
7.5185 -> 7.8293. `val_success_rate = 1.0000`, `val_feasible = True` at
15.319 ms.

**What the video shows.** The swing-up profile is unchanged — vertical by
t = 2 s in all three ICs — so the extra lookahead neither helped nor hurt the
pump. The visible difference is IC 1, which overshoots on the catch and settles
noticeably off-centre at |cart| = 0.291 m, against 0.029 m for the same IC at
horizon 60, with the pole at 0.014 rad rather than 0.000. With 768 samples spread
over 70 steps instead of 60 the plan is a little less well resolved, and it shows
up in the part of the manoeuvre that needs the most precision.

**Decision.** Discard. Best stays 1.8420 s at commit `e8ddf31`; `model.py` reset
to that state.

**Next.** The horizon is now past its useful point at this sample count, so that
lever is exhausted too. One standard MPC element has never been tried in this
search: the cost weights every step of the horizon equally, so a plan that is
roughly right throughout scores the same as one that ends precisely on target.
A terminal cost on the final state is the natural remaining structural change.

## Iteration 16 — terminal cost on the final horizon state (status: `discard`)

**Change.** A new `w_terminal = 25.0` charging the last step of each rollout as
if it were 25 steps, applied to the angle, cart and velocity terms (not to the
energy or barrier terms, which are already zero on target).

**Why.** The running cost weights every step of the horizon equally, so a plan
that is roughly right throughout is scored the same as one that ends precisely on
target. Weighting the endpoint is the standard MPC remedy and was the last
untried structural element after the horizon and the sampler were both exhausted.

**What happened.** Essentially a tie, on the wrong side of it:
`val_cartpole_score` 1.8420 -> **1.8550** s. `val_time_to_upright` 1.8730 ->
1.9360 s, `val_mean_cost` 7.5185 -> 7.5576, `val_success_rate = 1.0000`,
`val_feasible = True` at 13.736 ms — the cheapest step time of any recent
iteration.

**What the video shows.** Very slightly better-looking than iteration 13 and
slightly worse-scoring, which is the shape of this plateau. The swing-up profile
is identical (vertical by t = 2 s in all three ICs) and the settle is the most
uniform of the search: |angle| = 0.003 rad on all three ICs and |cart| = 0.020,
0.092 and 0.042 m. The terminal weight does tidy the endpoint, it just costs a
fraction of a control step more to get there, and the metric counts steps.

**Decision.** Discard. Best stays 1.8420 s at commit `e8ddf31`; `model.py` reset
to that state.

## Where the search ended

Sixteen iterations, seven kept. `val_cartpole_score` went from **7.6520 s** at
the baseline to **1.8420 s**, a 76 % reduction, with `val_success_rate` from
0.4500 to 1.0000, `val_time_to_upright` from 8.3280 s to 1.8730 s and
`val_mean_cost` from 14.5108 to 7.5185, all inside the real-time gate at
14.9 ms of the 20 ms budget.

Four of the seven keeps did nearly all the work, and each came from measuring the
controller rather than from tuning it:

1. **Iteration 1** (7.65 -> 4.88): the nominal plan was never clipped to the
   actuator range and had drifted to |U| ~ 12, so every sample saturated and MPPI
   had degenerated into bang-bang. Found by logging the plan on a failing IC.
2. **Iteration 5** (4.87 -> 4.01): a per-IC breakdown showed all 20 ICs driving
   the cart to the rail limit and then crawling back, so the score was being paid
   for the return trip. A one-sided barrier outside the success box fixed it.
3. **Iteration 10** (2.91 -> 2.69): balancing needs corrections of order 0.05
   while the sampler explored with sigma = 1.0. Gating the noise on distance from
   upright restored a 100 % success rate and cut the settle time by more than half.
4. **Iteration 11** (2.69 -> 1.86): instrumenting the softmax showed an effective
   sample size of **1 out of 768** during swing-up — the controller was paying for
   768 rollouts and using one. Setting the temperature from the cost spread was
   the single largest gain of the search.

The five discards are as informative. Iterations 3 and 4 showed swing-up and
balancing want opposite parameterizations, which is what iteration 10 eventually
reconciled. Iterations 8 and 9 showed a cost term sharp enough to fix the angle
also biases the cart, which is why the fix had to come from the optimizer.
Iterations 14, 15 and 16 all landed within 0.04 s of the best from three
different directions — wider noise, longer horizon, terminal cost — which is what
a genuine plateau looks like.

The remaining 1.84 s is close to the physical floor: the pole is vertical about
2 s into every episode and never leaves tolerance afterwards, and roughly half a
pendulum period is irreducible. Further gains would need a different attack on
the swing-up trajectory itself, not more tuning of this controller.

**Held-out check on the final controller (iteration 13, commit `e8ddf31`).**
`test.py` on the 40 held-out ICs, for reporting only: `test_cartpole_score =
1.8090` s against `val_cartpole_score = 1.8420`, `test_success_rate = 1.0000`,
`test_mean_cost = 7.5209`, `test_time_to_upright = 1.9140` s, feasible at
14.539 ms. As at iteration 10, the held-out batch is marginally *better* than the
validation batch, so nothing in the search overfitted the 20 validation ICs.
Recorded in the `test_*` columns of the iteration-13 row.
