# Pending Candidate Proposal

- intended_run_id: run_009
- goal_version: 1
- incumbent_run: run_007
- created_at: 2026-10-15T22:37:30+02:00
# Candidate proposal: run_009 — intermediate disturbance responsiveness with reinforced drone separation (from run_007)

## Behavioral issue
Balance obstacle avoidance in hard encounters against pillar and inter-drone safety. Incumbent run_007: safe success 95%, one deep floating-obstacle pass (ell2, depth 0.68; purple drone in the hard case), 8 central-pillar and 2 outer-pillar clipping rollouts. run_008 (mixed) removed floating-obstacle violations entirely but increased outer-pillar contacts and reduced inter-drone clearance.

## Relevant feedback
feedback_0008 (run_008, mixed): the purple drone now avoids the floating obstacle in the hard case, "which is what we were trying to solve for a while"; smoother commands welcome; but slightly lower safe success, increased pillar violations and reduced inter-drone clearance. "Please retain the insight from this attempt ... I'd like a more targeted, better-balanced change that preserves the improved obstacle avoidance while addressing the safety regressions and maintaining reliable settling."
feedback_0007: preserve settling and smoothness; a modest effort increase is acceptable, not a large one.

## Evidence and analysis (supported by archived validation rollouts)
Effect of the IMC-residual input scale (all else equal, parents run_006 -> run_007 -> run_008-config):
- scale 1 (run_006): floating-obstacle rollouts 10, central pillar (box1) 31, outer pillars (box0+box2) 5, median inter-drone clearance 0.071 m.
- scale 25 (run_007): floating 1 (depth 0.68), box1 8 (max depth 4.7 cm), outer 2, clearance 0.066 m, safe success 95.0%.
- scale 50 (run_008): floating 0, box1 8 (max depth 2.3 cm), outer 6 (box0 5), clearance 0.056 m, collisions 0.017 samples/rollout (run_007: 0.008), safe success 93.3%; smoother (command-change RMS 0.061 vs 0.066).
- In run_008 the purple drone's (drone3) remaining failures are associated with early disturbances pushing it away from the center (x shift -1.61 sd) toward the outer left pillar, the opposite of the inward drift seen at scales 1 and 25: the response now overshoots for strong disturbances.
- Median inter-drone clearance falls monotonically with the input scale.

## Hypothesis
Not yet established: disturbance responsiveness has a dose optimum. At 25 the correction is too weak for the strongest inward disturbances (one deep floating-obstacle pass); at 50 it over-corrects outward and drones pass closer to each other. An intermediate scale of 35 (with the input clip scaled to 1.4 so clipping stays at ~3.3 sd, as in run_007/run_008) should retain most of the floating-obstacle and central-pillar benefit while reducing the outward over-correction. Because tighter inter-drone spacing accompanies stronger disturbance responses, the pairwise separation penalty is raised moderately (40 -> 60) so the REN keeps drones apart while making these corrections; run_002 established that this term controls separation without degrading settling.

## Candidate change
config/candidate_config.yaml only, parent = run_007 (incumbent; commit 1ec2c18 configuration). run_008 is not used as parent (mixed, not authorized); its result informs the dose.
- controller_input_scales.imc_residual: 25 -> 35
- controller_input_clip: 1.0 -> 1.4
- loss_weights.pairwise_distance_barrier_running: 40 -> 60
Unchanged: velocity weights 135, obstacle and boundary weights, stabilizing gains, REN, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
The purple drone and others avoid the floating hazards in hard cases as in run_008, while passing closer to the middle of their gates (fewer outer- and central-pillar contacts) and keeping comfortable distance from each other; settling and smoothness as in run_007/run_008.

## Expected diagnostics
Floating-obstacle violations near zero; box0+box1+box2 violating rollouts at or below run_007 (10); median inter-drone clearance at or above run_007 (0.066 m) and no collision samples; safe success >= 95%; settling 100%; control effort within a modest increase of run_007 (47.3).

## Possible regressions
- An intermediate dose may combine the weaknesses of both (a floating-obstacle pass returns while outer contacts remain).
- A stronger pairwise term may push drones apart into pillars or hazards in the gates, or slow settling.
- Single-seed training noise can blur a dose comparison of this size.
