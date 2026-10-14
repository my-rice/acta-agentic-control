# Pending Candidate Proposal

- intended_run_id: run_002
- goal_version: 1
- incumbent_run: run_001
- created_at: 2026-10-14T12:48:28+02:00
# Candidate proposal: run_002 — stronger inter-drone separation penalty on the accepted run_001 controller

## Behavioral issue
Inter-drone safety. With run_001 (incumbent) drones settle reliably and obstacle violations dropped, but drones come closer to each other: mean collisions 0.29 per rollout (run_000: 0.22), minimum inter-drone clearance p75 0.053 m and p95 0.104 m (run_000: 0.083 / 0.184). The human saw collisions in several videos, notably the purple and orange drones.

## Relevant feedback
feedback_0001 (run_001, accepted): Candidate "considerably better at settling and obstacle violations"; "in several videos you can see drones (notably the purple and orange ones, colliding) and the inter-drone clearence is actually worse. I would in general like a safer driving."
feedback_0000 (baseline): arrive and hold position reliably; safety alongside settling.

## Hypothesis
The only training signal for inter-drone separation is the pairwise_distance_barrier term, which is both narrow and weak relative to the other safety terms. It is active only when two drones are closer than min_dist + collision_security_margin = 0.1425 m (a 3 cm band beyond the 0.1125 m collision distance), and inside that band contributes about 4 x (50-70) per step, while obstacle terms carry weights of 2200-8000. With run_001's stiffer stabilizing layer the drones cross the room faster, spend fewer steps inside the band, and the averaged running loss barely registers a near miss; the optimizer therefore traded inter-drone clearance for settling and obstacle avoidance. Raising the barrier weight by an order of magnitude should make near misses costly enough for the REN to learn earlier lateral/vertical deconfliction in the gate crossings, without touching the stabilizing layer that produced the accepted settling behavior.

## Candidate change
config/candidate_config.yaml only, parent = run_001 (incumbent, commit 5411ab1 configuration):
- loss_weights.pairwise_distance_barrier_running: 4.0 -> 40.0
Everything else unchanged (stabilizing-layer gains, box weight 8000, other loss weights, REN, mean objective, optimizer, 7,200 s cap, early stopping disabled).

## Expected visible effect
Drones keep visibly more distance from each other when crossing, fewer or no drone-drone contacts (including the purple/orange encounters), while still arriving and holding position.

## Expected diagnostics
Lower mean collisions; higher minimum inter-drone clearance, especially in the lower tail (p05) and the upper quantiles; settled fraction and settling time similar to run_001; safe-success rate up if collisions were the limiting factor.

## Possible regressions
- Deconfliction detours may push drones toward pillars, ellipsoids or room bounds, raising obstacle/boundary violations.
- Waiting or yielding manoeuvres may delay settling.
- The barrier's 1/d^2 shape inside its narrow band can produce sharp corrective commands (smoothness, control-change RMS).
- The loss definition changes, so mean_cost is not comparable with the incumbent.
