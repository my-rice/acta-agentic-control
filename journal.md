# Calibration journal

## Iteration 0 - baseline (2026-09-28T16:11:37)

Frozen baseline parameters on the tuning scenario. race 39.6 s, mean v 8.88 m/s, jerk 3.53 m/s^3, min TTC 2.34 s, min clearance 1.61 m, overtakes 2/2.

## Iteration 1 - keep (2026-09-29T12:51:21, claude-opus-5)

**Feedback:** "I want to drive faster and get past these cars sooner."

**Agent reasoning:** Road is corner-speed limited and the pass was gated 117 steps by the corner gate, so I raise a_lat_max and relax the overtake zone factor.

**Hypothesis:** Higher corner speeds and an earlier-permitted pass should cut race time and raise mean speed, with modestly higher steer rate and CTE.

**Changes:** planner: a_lat_max 3->3.8, overtake_zone_factor 1->0.85

**Outcome:** retained. race 32.0 s (-7.6), mean v 10.96 m/s (+2.07), jerk 2.59 m/s^3 (-0.94), min TTC 3.46 s (+1.13), min clearance 1.60 m (-0.00), overtakes 2/2.

**Preference check:** steer rate 0.182->0.173 (-5%); speed err 2.39->1.35 (-43%); mean speed 8.88->11 (+23%); time 39.6->32 (-19%); cte 0.223->0.217 (-3%)

**Confidence / warnings:** 0.62 / Higher a_lat_max raises reference corner speed; watch rms_cross_track_err and max_road_boundary_violation_m for a worsening trend.; Lower overtake_zone_factor accepts passes on shorter straights; monitor min_body_clearance_m and same-lane TTC.; Solver deadline miss rate is already ~10% at N=7; faster driving may increase it (telemetry only).
