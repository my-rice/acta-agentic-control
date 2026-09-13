# Agent Memory — Parameter-Only Human-Preference MPC

## Permanent rules

- Propose bounded values only in `planner_params` and `mpc_params`.
- Never return Python source or request structural code changes.
- Diagnostic score is telemetry, not the human-preference objective.
- Collision or body overlap is a hard failure and reverts the change.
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

Rows contain post-change metrics. Full feedback and every response/failure are
also saved under the profile-specific `logs/`, `results/`, and `iterations/`
folders.

| # | Diagnostic (Δ) | Overtakes | Outcome | Time | Mean v | Speed err | Jerk | Steer rate | CTE | Feedback | Parameter change | Preference check |
|---|----------------|-----------|---------|------|--------|-----------|------|------------|-----|----------|------------------|------------------|
| 1 | 0.53 (-0.04) | 2/2 | KEPT | 33.3s | 10.54 | 1.327 | 2.95 | 0.170 | 0.21 | I want to drive faster and get past these cars sooner. | Overtake was gated 118 steps by the corner zone rule; loosening the zone factor and raising cruise speed targets earlier passes and faster travel. [planner: overtake_zone_factor=0.87] | jerk 3.53->2.95 (-16%); steer rate 0.185->0.17 (-8%); speed err 2.37->1.33 (-44%); mean speed 8.88->10.5 (+19%); time 39.5->33.3 (-16%) |
| 2 | 0.52 (-0.01) | 2/2 | KEPT | 33.1s | 10.59 | 1.280 | 2.73 | 0.179 | 0.21 | Still too slow behind the car ahead. Commit to the overtake earlier. | Raised trigger_dist so the lane change starts at a much larger gap, and eased the corner gate slightly to allow the earlier commit. [planner: trigger_dist=36, overtake_zone_factor=0.8] | speed err 1.33->1.28 (-4%); mean speed 10.5->10.6 (+0%); time 33.3->33.1 (-1%) |
| 3 | 0.57 (+0.05) | 2/2 | KEPT | 32.1s | 10.97 | 1.737 | 3.08 | 0.183 | 0.23 | Faster on the straights please; I don't mind a firmer ride. | Human wants more straight-line speed and accepts a firmer ride, so I raised cruise_speed and speed-tracking weight. [planner: cruise_speed=19; MPC: Q_v=2800] | jerk 2.73->3.08 (+13%); steer rate 0.179->0.183 (+2%); speed err 1.28->1.74 (+36%); ax tracking 1.58->1.55 (-2%); mean speed 10.6->11 (+4%); time 33.1->32.1 (-3 |
| 4 | 0.59 (+0.01) | 2/2 | KEPT | 30.8s | 11.41 | 1.510 | 2.89 | 0.181 | 0.24 | You may still increase speed, to reduce finish time. | Corner speed cap, not cruise, now limits pace, so I raised a_lat_max and cruise_speed to lift speed through curves and straights. [planner: a_lat_max=3.6, overtake_zone_factor=0.8] | jerk 3.08->2.89 (-6%); speed err 1.74->1.51 (-13%); mean speed 11->11.4 (+4%); time 32.1->30.8 (-4%); cte 0.233->0.242 (+4%) |

## Interpretation reminders

- Faster and less smooth can be preferred when the human explicitly accepts
  that trade-off.
- Comfort-oriented feedback may intentionally increase completion time.
- For unsafe return toward the next vehicle, tune `return_front_gap` or
  `return_lc_length`; do not suppress the feedback text.
- Empty or invalid agent output is an experiment failure, not a preference
  result.
