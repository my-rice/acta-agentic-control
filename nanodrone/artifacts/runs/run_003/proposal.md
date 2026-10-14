# Pending Candidate Proposal

- intended_run_id: run_003
- goal_version: 1
- incumbent_run: run_002
- created_at: 2026-10-14T15:07:48+02:00
# Candidate proposal: run_003 — gentler transit and stronger obstacle field for smooth, wider arcs

## Behavioral issue
With run_002 (incumbent) settling is reliable (median 144 steps), collisions are zero and safe success is 0.77, but obstacle clearance is tight (median 0.033 m; 0.42 box-obstacle violation samples per rollout; worst box penetration 0.056 m, worst ellipsoid penetration 0.24 m) and command changes remain large: control smoothness cost median ~72.7, versus ~47.7 for the original baseline before the stabilizing layer was stiffened in run_001.

## Relevant feedback
feedback_0002 (run_002, accepted): "obstacle clearance still needs attention. Now that settling is working well, I would prioritize smoother trajectories and more comfortable safety margins over reductions in settling time." "I'm happy to accept slightly slower arrivals if the drones follow smooth, well-separated arcs and still settle reliably."
feedback_0001: "I would in general like a safer driving."

## Hypothesis
Since run_001 the position prestabilizer drives every drone toward its target along the straight start-to-goal direction with up to 0.10 rad of tilt; at the transit distances (~1.5-2.3 m) its tilt command is saturated for most of the crossing. The REN must bend these fast, saturated straight lines around pillars and ellipsoids, which produces sharp corrections and small margins. Lowering the transit tilt cap reduces transit speed and the strength of the straight-line pull, so the same REN correction produces wider, smoother arcs. Near the goal the cap is inactive (0.08 x 0.12 m error = ~0.01 rad), so the well-damped terminal holding that made settling reliable is preserved. Raising the obstacle penalties in the same proportion strengthens the smooth repulsive field around pillars and ellipsoids, so the extra time in transit is used to keep larger clearance instead of brushing obstacles.

## Candidate change
config/candidate_config.yaml only, parent = run_002 (incumbent):
- pre_stab_max_tilt: 0.10 -> 0.07
- loss_weights.box_obstacle_running: 8000 -> 12000
- loss_weights.ellipsoid_obstacle_running: 2200 -> 3300
Unchanged: attitude-mixer gains, position kp/kd, z and yaw prestabilizer settings, pairwise barrier weight 40, boundary weight, state weights, REN, mean objective, optimizer, 7,200 s cap, early stopping disabled.

## Expected visible effect
Drones fly slightly slower, smoother, rounder paths around pillars and floating hazards with visibly more room, keep their separation from each other, and still arrive and hold position.

## Expected diagnostics
Higher obstacle clearance (median and lower tail), fewer box-obstacle and ellipsoid violations, smaller worst penetrations; lower control smoothness cost and control-change RMS; settled fraction similar to run_002 with somewhat later settling time; inter-drone clearance at least maintained.

## Possible regressions
- Slower transit could delay settling beyond what the human considers "slightly slower", or leave some drones unsettled at the horizon.
- Slower drones spend longer near each other in the gate crossings, which could reduce inter-drone clearance.
- Stronger obstacle repulsion could push drones toward room bounds or into each other in the gates.
- Loss weights change, so mean_cost is not comparable with the incumbent.
