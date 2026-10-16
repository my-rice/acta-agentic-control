# Pending Candidate Proposal

- intended_run_id: run_010
- goal_version: 1
- incumbent_run: run_007
- created_at: 2026-10-16T13:30:48+02:00
# Candidate proposal: run_010 — rebalance all short-range safety terms together at run_009's disturbance dose (from run_007)

## Behavioral issue
Overall safety in the crowded pre-gate region. Incumbent run_007: safe success 95.0% (12/240 unsafe: central pillar 8, outer pillar 2, one deep floating-obstacle pass by the purple drone, one boundary, one pair). run_008 and run_009 fixed the purple-drone floating-obstacle case and (run_009) improved drone separation, but safe success fell to 93.3% and 89.2%, with more pillar and boundary failures.

## Relevant feedback
feedback_0009 (run_009, mixed): hard-case improvement valuable, separation better, "the right direction also given run 8 results"; but safe successes fell further with worse pillar and boundary clearance. "Please retain the useful insight from runs 8 and 9, but reassess why improving that side creates failures elsewhere. Safety takes priority over further effort reductions ... comfortable with a modest increase in effort if it improves overall safety while preserving reliable settling and smooth motion."
feedback_0008 (run_008, mixed): keep the improved obstacle avoidance; address pillar and separation regressions.

## Evidence and analysis (supported by archived validation rollouts and training curves)
Reassessment of why fixing one side creates failures elsewhere:
- Not overfitting: the train/internal-validation gap at the selected checkpoint is 3-4% for run_006 through run_009 and does not grow with the residual input scale.
- Not gate-partner conflicts: drones that share a gate in opposite directions (0/2, 1/3) are farther apart at pillar-hit time (median 0.45-0.50 m) than when no hit occurs (0.33 m) and pass ~0.2 m apart vertically.
- Where failures are: pillar entries occur at the central pillar's approach corners (median entry ~(+-0.19, -+0.18)), at ~1.1 s, next to the central floating hazards ell2 (-0.18,-0.08) and ell3 (0.18,0.20). This is where each same-side pair (drones 0/1 and 2/3) swaps lateral order before the gates. In the 20 steps before a pillar hit the nearest drone is usually that crossover partner (run_009: drone0's nearest is drone1 in 9 of 19 hits), and pillar-hit cases entered the pairwise barrier's activation band 4-8x more often than average (11-20% vs 2.5-3.6%).
- All safety terms are short-range: the pairwise barrier acts only within 0.1425 m, and the box/ellipsoid fields decay within roughly 0.1 m of the expanded obstacles. In the crowded corner region a repulsion from one term pushes the drone toward the next constraint.
- Raising one safety term alone has repeatedly moved failures to the terms that were not raised: run_003 raised box/ellipsoid weights (with a lower tilt cap) and boundary-violating rollouts rose 23 -> 49; run_009 raised only the pairwise weight (40 -> 60) and central-pillar rollouts rose 8 -> 17 (the input scales 25 and 50 both gave 8, so the scale is unlikely to explain this) and boundary rollouts 1 -> 8.
- Unsafe rollouts are already in the high-cost tail (median 91st-94th cost percentile), so the objective sees them, but the safety-term increments are small relative to tracking (unsafe vs safe median cost 663-666 vs 617-623).
- Residual input scale: 25 -> 1 deep floating-obstacle pass; 35 and 50 -> none (purple hard case solved), so the useful insight from runs 8/9 is a dose of ~35.

## Hypothesis
Not yet established: the regressions come from imbalance among the short-range safety terms, not from the disturbance-responsiveness direction. Keeping run_009's dose (scale 35, clip 1.4, pairwise 60) while scaling the box, ellipsoid and boundary weights by the same 1.5x as the pairwise term restores the run_007 balance between all safety terms, but at a higher safety-to-tracking ratio. The REN should then resolve the crowded corner by trading tracking (slightly slower or wider paths) rather than by trading one constraint for another, preserving the floating-obstacle and separation gains while recovering pillar and boundary clearance. This candidate differs from run_009 only in these three obstacle/boundary weights, so it directly tests the balance hypothesis.

## Candidate change
config/candidate_config.yaml only, parent = run_007 (incumbent; commit 1ec2c18 configuration). run_008/run_009 are not parents (mixed); their results set the dose.
- controller_input_scales.imc_residual: 25 -> 35; controller_input_clip: 1.0 -> 1.4 (as run_009)
- loss_weights (all short-range safety terms x1.5 relative to run_007): pairwise_distance_barrier_running 40 -> 60; box_obstacle_running 8000 -> 12000; ellipsoid_obstacle_running 2200 -> 3300; box_bounds_running 2400 -> 3600
Unchanged: state-tracking weights (including velocity 135), terminal and control weights, stabilizing gains, REN, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
The purple drone keeps avoiding the floating obstacle in the hard case and drones keep their separation as in run_009, while they no longer clip the central pillar's corners during the pre-gate crossover or swing into the wall behind their goals; settling stays reliable and motion smooth, possibly with slightly wider, slower paths.

## Expected diagnostics
Safe success at or above run_007 (95%); pillar-violating rollouts at or below run_007 (10) and boundary at or below 1; floating-obstacle violations ~0; inter-drone clearance like run_009; settling 100% with median time similar (<= ~3.6 s); command effort up at most modestly from run_007 (47.3).

## Possible regressions
- A lower tracking share of the loss may slow settling or leave small terminal offsets.
- Short-range terms with higher weights can still produce sharp corrections, reducing smoothness.
- If the imbalance hypothesis is wrong, failures may persist or shift again; single-seed training noise also limits how small a difference can be attributed.
