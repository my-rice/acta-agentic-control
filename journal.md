# Calibration journal

## Iteration 0 - baseline (2026-09-28T16:11:37)

Frozen baseline parameters on the tuning scenario. race 39.6 s, mean v 8.88 m/s, jerk 3.53 m/s^3, min TTC 2.34 s, min clearance 1.61 m, overtakes 2/2.

## Iteration 1 - keep (2026-09-29T13:10:05, claude-opus-5)

**Feedback:** "Drive more smoothly"

**Agent reasoning:** Lane-change ramps are already at their 32 m maximum, so I raised the MPC steering-rate and jerk penalties to smooth control.

**Hypothesis:** Lower rms_jerk and rms_steer_rate with slightly higher speed error and marginally longer race time.

**Changes:** MPC: dR_steer 6000->10000, dR_acc 30->90

**Outcome:** retained. race 39.6 s (+0.0), mean v 8.90 m/s (+0.02), jerk 3.35 m/s^3 (-0.18), min TTC 2.33 s (-0.01), min clearance 1.60 m (-0.00), overtakes 2/2.

**Preference check:** jerk 3.53->3.35 (-5%); smooth 0.25->0.237 (-5%); steer rate 0.182->0.191 (+5%); speed err 2.39->2.41 (+1%); time 39.6->39.6 (+0%)

**Confidence / warnings:** 0.72 / Solver deadline miss rate is already ~10% with peak 1.25 s; stiffer rate penalties may slightly increase solve effort — consider reducing N if this worsens.

## Iteration 2 - keep (2026-09-29T13:14:04, claude-opus-5)

**Feedback:** "It is ok to be slow, I want to remain in my lane for most of the time"

**Agent reasoning:** Human prefers staying in their own lane and accepts slowness, so I raised the corner gate to 1.5 to permit passes only with ample straight.

**Hypothesis:** Far fewer/later lane changes and less time in the opposing lane; longer race time and lower mean speed, no contact.

**Changes:** planner: overtake_zone_factor 1->1.5

**Outcome:** retained. race 39.5 s (-0.1), mean v 8.91 m/s (+0.01), jerk 3.32 m/s^3 (-0.03), min TTC 2.33 s (-0.00), min clearance 1.60 m (-0.01), overtakes 2/2.

**Preference check:** speed err 2.41->2.36 (-2%); mean speed 8.9->8.91 (+0%); time 39.6->39.5 (-0%)

**Confidence / warnings:** 0.68 / Feedback said 'most of the time', not 'never', so I delayed rather than disabled overtaking; if the human meant never overtake, set overtake_enabled=0 next.; Longer following at reduced speed may lengthen race time noticeably.

## Iteration 3 - keep (2026-09-29T13:19:48, claude-opus-5)

**Feedback:** "do not overtake abruptly"

**Agent reasoning:** Ramps already max; to make passes less abrupt I start the lane change much earlier (trigger_dist 18->35) and soften the lateral envelope (a_lat_max 3.0->2.6).

**Hypothesis:** Gentler, earlier-initiated lane changes: lower steer rate and jerk during the pass, slightly longer race time.

**Changes:** planner: trigger_dist 18->35, a_lat_max 3->2.6

**Outcome:** retained. race 40.3 s (+0.8), mean v 8.76 m/s (-0.15), jerk 3.23 m/s^3 (-0.10), min TTC 2.22 s (-0.11), min clearance 1.54 m (-0.05), overtakes 2/2.

**Preference check:** jerk 3.32->3.23 (-3%); steer rate 0.191->0.195 (+2%); time 39.5->40.3 (+2%)

**Confidence / warnings:** 0.72 / Lower a_lat_max also caps corner speed, so mean speed may drop slightly; Corner gate still at 1.5, so passes remain rare; effect on overtake smoothness may be limited to the one straight where passing is allowed
