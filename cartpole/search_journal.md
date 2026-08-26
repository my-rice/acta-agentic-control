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
