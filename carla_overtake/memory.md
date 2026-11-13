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
| 1 | 0.56 (-0.01) | 2/2 | KEPT | 31.0s | 11.33 | 1.451 | 2.82 | 0.175 | 0.23 | drive faster | Mean speed (8.9) is far below cruise, dominated by the corner speed profile, so I raised the lateral envelope and cruise target. [planner: cruise_speed=18, a_lat_max=3.8] | jerk 3.53->2.82 (-20%); steer rate 0.182->0.175 (-4%); speed err 2.39->1.45 (-39%); mean speed 8.88->11.3 (+27%); time 39.6->31 (-22%) |
| 2 | 0.61 (+0.05) | 2/2 | KEPT | 30.4s | 11.59 | 1.967 | 3.10 | 0.177 | 0.25 | you may increase the cruise speed on straight road | Human explicitly asked for higher straight-road speed, so I raised only cruise_speed from 18 to 22 m/s. [planner: cruise_speed=22] | speed err 1.45->1.97 (+36%); mean speed 11.3->11.6 (+2%); time 31->30.4 (-2%) |

## Interpretation reminders

- Faster and less smooth can be preferred when the human explicitly accepts
  that trade-off.
- Comfort-oriented feedback may intentionally increase completion time.
- For unsafe return toward the next vehicle, tune `return_front_gap` or
  `return_lc_length`; do not suppress the feedback text.
- Empty or invalid agent output is an experiment failure, not a preference
  result.
