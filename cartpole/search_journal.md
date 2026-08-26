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
