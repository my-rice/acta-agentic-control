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
