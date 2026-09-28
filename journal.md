# Calibration journal

## Iteration 0 - baseline (2026-09-28T16:11:37)

Frozen baseline parameters on the tuning scenario. race 39.6 s, mean v 8.88 m/s, jerk 3.53 m/s^3, min TTC 2.34 s, min clearance 1.61 m, overtakes 2/2.

## Iteration 1 - keep (2026-09-28T17:26:36, claude-opus-5)

**Feedback:** "drive faster"

**Agent reasoning:** Mean speed (8.9) is far below cruise, dominated by the corner speed profile, so I raised the lateral envelope and cruise target.

**Hypothesis:** Higher corner and straight-line speeds cut race time and raise mean speed, with modestly higher steer rate and jerk.

**Changes:** planner: cruise_speed 16->18, a_lat_max 3->3.8

**Outcome:** retained. race 31.0 s (-8.6), mean v 11.33 m/s (+2.44), jerk 2.82 m/s^3 (-0.70), min TTC 3.46 s (+1.12), min clearance 1.60 m (-0.00), overtakes 2/2.

**Preference check:** jerk 3.53->2.82 (-20%); steer rate 0.182->0.175 (-4%); speed err 2.39->1.45 (-39%); mean speed 8.88->11.3 (+27%); time 39.6->31 (-22%)

**Confidence / warnings:** 0.68 / Solver deadline miss rate is already 9.8% with N=7; higher speeds may increase tracking effort — watch feasibility and corridor slack next round.; Corner gate still blocked the first pass for 117 steps due to a tight R=6 m bend; if speed alone is insufficient I will revisit overtake_zone_factor.
