# Pending Candidate Proposal

- intended_run_id: run_001
- goal_version: 1
- incumbent_run: run_000
- created_at: 2026-10-14T08:33:06+02:00
# Candidate proposal: run_001 — stiffer, well-damped goal holding with rebalanced pillar penalty

## Behavioral issue
Settling: drones arrive near their targets but drift in and out of the goal region instead of holding position. Pooled validation: 21.7% settled, median settling time at the full horizon, 2.5% safe success. In the representative example the aggregate distance to target reaches ~0.2 m around step 110 and then wanders between ~0.15 and ~0.35 m until the end; the hard-case trajectory plot shows drones looping around their targets. Alongside: pillar pass-through (blue drone in hard-case and worst-safety; mean 5.04 box-obstacle violation samples per rollout).

## Relevant feedback
feedback_0000 (baseline): "The main problem is settling: the drones arrive near their target areas but keep drifting in and out of the target region significantly ... I want them to arrive and hold position reliably." "Safety also needs improvement: the blue drone passes through a pillar in the hard-case and worst-safety examples ... this needs attention alongside settling."

## Hypothesis
The fixed-form stabilizing layer is too weak and too poorly damped to hold position, so terminal regulation is left to the small REN correction (output_amplification 0.02), which produces the observed wandering around the targets.
- Attitude mixer: roll/pitch kp=8e-5, kd=2e-5 with the MJCF inertia Ixx=Iyy=2.3951e-5 gives a ~1.8 rad/s inner loop with damping ratio ~0.23 (strongly under-damped).
- Position prestabilizer: kp_xy=0.014, kd_xy=0.06, max_tilt=0.04 rad gives a ~0.37 rad/s outer loop and at most ~0.4 m/s^2 of lateral correction, slow relative to the 9 s horizon.
Raising these to the base system configuration's reference values (inner ~4.1 rad/s, damping ~0.8; outer ~0.9 rad/s, damping ~0.9; 0.10 rad tilt authority) should make arriving and holding a property of the stabilizing layer, freeing the REN for transit behavior. Because a stronger pull toward the goal also pulls harder along direct start-to-goal lines, which cross the pillar row, the box-obstacle penalty is raised in the same candidate so the learned correction keeps the incentive to route through the gates.

## Candidate change
config/candidate_config.yaml only:
- roll_kp, pitch_kp: 8e-5 -> 4e-4; roll_kd, pitch_kd: 2e-5 -> 1.6e-4; yaw_rate_kp: 4e-6 -> 5e-5
- pre_stab_kp_xy: 0.014 -> 0.08; pre_stab_kd_xy: 0.06 -> 0.16; pre_stab_max_tilt: 0.04 -> 0.10; pre_stab_kp_yaw: 0.5 -> 0.7
- loss_weights.box_obstacle_running: 4000 -> 8000
Unchanged: z-axis prestabilizer gains and thrust clip, REN dimensions/initialization/output shaping, other loss weights and Q diagonal, mean objective, optimizer and batching, 7,200 s cap, early stopping disabled.

## Expected visible effect
Drones arrive and then stay at their targets rather than looping in and out of the goal region; fewer pillar pass-throughs, including the blue-drone cases.

## Expected diagnostics
Higher settled fraction and earlier settling; lower final position error and tracking RMSE; goal-distance curves that flatten inside the tolerance in the second half of the horizon; fewer box-obstacle violations and smaller worst box penetration; higher safe-success rate.

## Possible regressions
- Faster transit could reduce inter-drone clearance in the gate crossings or increase ellipsoid/boundary violations.
- The stronger direct pull may still dominate the REN detour in some scenarios, leaving pillar pass-through unchanged or worse despite the higher penalty.
- Stiffer attitude loop and larger tilt authority may increase command changes (control-change RMS, smoothness) and control effort.
- The higher box weight changes the loss definition, so mean_cost is not comparable with the incumbent.
