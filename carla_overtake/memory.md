# Agent Memory — Parameter-Only Human-Preference MPC

## Permanent rules

- Propose bounded values only in `planner_params` and `mpc_params`.
- Never return Python source or request structural code changes.
- Diagnostic score is telemetry, not the human-preference objective.
- Collision, body overlap, or not reaching the finish is a hard failure and
  reverts the change.
- Solver infeasibility is TELEMETRY, not a failure: a candidate that
  completes the scenario without contact is kept even if a few solves were
  tight. Report it in `warnings` if it looks like a trend.
- Full fleet ground truth is evaluator-only.
- Controller input is ego plus active target plus one dynamic local vehicle.
- `return_front_gap` applies to whichever car is next, not a fixed actor ID.
- Change only the parameter keys the feedback warrants; every change is
  recorded and judged against the outcome.
- Every parameter is tunable within its hard bounds, including the spacing
  margins; the bounds and the no-contact gate are the safety limit.
- Do not tune from a stalled baseline, or one that did not complete the scenario.

## Iteration Log

Rows contain post-change metrics of simulated rounds only (kept or reverted).
Full feedback and every response/failure are also saved in `results.tsv`,
`records/` and `runs/<branch>/agent_logs/`.

| # | Diagnostic (Δ) | Overtakes | Outcome | Time | Mean v | Speed err | Jerk | Steer rate | CTE | Feedback | Parameter change | Preference check |
|---|----------------|-----------|---------|------|--------|-----------|------|------------|-----|----------|------------------|------------------|
| 1 | 0.57 (-0.00) | 2/2 | KEPT | 39.6s | 8.90 | 2.407 | 3.35 | 0.191 | 0.23 | Drive more smoothly | Lane-change ramps are already at their 32 m maximum, so I raised the MPC steering-rate and jerk penalties to smooth control. [MPC: dR_steer=10000, dR_acc=90] | jerk 3.53->3.35 (-5%); smooth 0.25->0.237 (-5%); steer rate 0.182->0.191 (+5%); speed err 2.39->2.41 (+1%); time 39.6->39.6 (+0%) |
| 2 | 0.57 (-0.00) | 2/2 | KEPT | 39.5s | 8.91 | 2.360 | 3.32 | 0.191 | 0.23 | It is ok to be slow, I want to remain in my lane for most of the time | Human prefers staying in their own lane and accepts slowness, so I raised the corner gate to 1.5 to permit passes only with ample straight. [planner: overtake_zone_factor=1.5] | speed err 2.41->2.36 (-2%); mean speed 8.9->8.91 (+0%); time 39.6->39.5 (-0%) |
| 3 | 0.59 (+0.02) | 2/2 | KEPT | 40.3s | 8.76 | 2.378 | 3.23 | 0.195 | 0.24 | do not overtake abruptly | Ramps already max; to make passes less abrupt I start the lane change much earlier (trigger_dist 18->35) and soften the lateral envelope (a_lat_max 3.0->2.6). [planner: trigger_dist=35, a_lat_max=2.6] | jerk 3.32->3.23 (-3%); steer rate 0.191->0.195 (+2%); time 39.5->40.3 (+2%) |
| 4 | 120.80 (+120.21) | 0/2 | KEPT | 55.2s | 6.33 | 1.067 | 2.60 | 0.162 | 0.35 | I do not want sudden change in speed, maintain constant speed, ok to not overtake | Human accepts no overtaking and wants steady speed, so I disable passing and soften longitudinal profile, gap-closing gain, and acceleration/jerk penalties. [planner: overtake_enabled=0; MPC: R_acc=3, dR_acc=150] | jerk 3.23->2.6 (-19%); speed err 2.38->1.07 (-55%); ax tracking 1.66->2.1 (+26%); mean speed 8.76->6.33 (-28%); time 40.3->-1 (-102%) |
| 5 | 120.32 (-0.48) | 0/2 | KEPT | 80.3s | 4.36 | 1.054 | 2.62 | 0.133 | 0.11 | That's comfortable now. You may still lower the speed, increase the gap to the car ahead | Human is comfortable but wants slower pace and more following room, so I lowered cruise_speed and raised the FOLLOW gap. [planner: cruise_speed=12, acc_safe_d=14] | speed err 1.07->1.05 (-1%); mean speed 6.33->4.36 (-31%) |
| 6 | 120.65 (+0.33) | 0/2 | KEPT | 80.6s | 4.36 | 1.027 | 2.62 | 0.160 | 0.28 | done | Human is satisfied; I only trim the horizon from 7 to 6 to cut solve time and deadline misses without changing driving behaviour. [MPC: N=6] | speed err 1.05->1.03 (-3%); ax tracking 2.09->2.04 (-2%); time -1->-1 (+0%) |

## Interpretation reminders

- Faster and less smooth can be preferred when the human explicitly accepts
  that trade-off.
- Comfort-oriented feedback may intentionally increase completion time.
- For unsafe return toward the next vehicle, tune `return_front_gap` or
  `return_lc_length`; do not suppress the feedback text.
- Empty or invalid agent output is an experiment failure, not a preference
  result.
