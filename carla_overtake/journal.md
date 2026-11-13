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

## Iteration 2 - keep (2026-09-28T17:30:33, claude-opus-5)

**Feedback:** "you may increase the cruise speed on straight road"

**Agent reasoning:** Human explicitly asked for higher straight-road speed, so I raised only cruise_speed from 18 to 22 m/s.

**Hypothesis:** Higher peak speed on straights lowers race time and raises mean speed; corner speeds and comfort should stay near current levels.

**Changes:** planner: cruise_speed 18->22

**Outcome:** retained. race 30.4 s (-0.6), mean v 11.59 m/s (+0.26), jerk 3.10 m/s^3 (+0.28), min TTC 3.48 s (+0.01), min clearance 1.60 m (-0.00), overtakes 2/2.

**Preference check:** speed err 1.45->1.97 (+36%); mean speed 11.3->11.6 (+2%); time 31->30.4 (-2%)

**Confidence / warnings:** 0.78 / solver_deadline_miss_rate is already 0.48 (avg 492 ms); higher speeds mean more distance covered per slow solve \u2014 monitor tracking, and consider reducing N if it degrades.; Corner speed profile still caps most of the route, so the gain may be limited to the straights.
