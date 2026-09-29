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
