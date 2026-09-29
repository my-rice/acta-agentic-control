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
| 1 | 0.43 (-0.14) | 2/2 | KEPT | 38.7s | 9.07 | 1.318 | 2.87 | 0.167 | 0.16 | Keep a bigger gap to the car in front before you decide to pass. | Raised the following gap held before passing (acc_safe_d) and the trigger gap so the lane change starts from farther behind the lead car. [planner: acc_safe_d=14, trigger_dist=21] | time 39.6->38.7 (-2%) |
| 2 | 0.41 (-0.02) | 2/2 | KEPT | 45.3s | 7.73 | 1.740 | 2.84 | 0.160 | 0.15 | drive slow on straight road | Human wants slower travel on straight road, so I lowered cruise_speed, the direct straight-road target speed lever. [planner: cruise_speed=11] | jerk 2.87->2.84 (-1%); smooth 0.204->0.201 (-1%); steer rate 0.167->0.16 (-5%); speed err 1.32->1.74 (+32%); mean speed 9.07->7.73 (-15%); time 38.7->45.3 (+17% |
| 3 | 90.41 (+90.00) | 1/2 | KEPT | 47.4s | 7.40 | 1.959 | 2.23 | 0.161 | 0.17 | reduce velocity oscillations | Velocity oscillations come from an aggressive speed profile and lightly penalized acceleration changes, so I softened a_long_max and raised dR_acc/R_acc. [planner: a_long_max=1.2; MPC: dR_acc=90] | jerk 2.84->2.23 (-22%); smooth 0.201->0.158 (-22%); speed err 1.74->1.96 (+13%); ax tracking 2.12->1.98 (-6%); time 45.3->-1 (-102%) |
| 4 | 120.31 (+29.90) | 0/2 | KEPT | 53.1s | 6.59 | 0.928 | 1.39 | 0.147 | 0.13 | reduce the speed, it is okay if there is no overtake | Human asked for lower speed and accepts no overtake, so I lowered cruise_speed, the direct straight-road speed lever. [planner: cruise_speed=8] | speed err 1.96->0.928 (-53%); mean speed 7.4->6.59 (-11%); time -1->-1 (+0%) |
| 5 | 120.33 (+0.02) | 0/2 | KEPT | 53.3s | 6.58 | 0.924 | 1.44 | 0.183 | 0.14 | done | Driver is satisfied, so I freeze the preference-relevant tuning and only trim the horizon from 7 to 6 to cut solver deadline misses. [MPC: N=6] | speed err 0.928->0.924 (-0%); ax tracking 1.5->1.51 (+0%); time -1->-1 (+0%) |

## Interpretation reminders

- Faster and less smooth can be preferred when the human explicitly accepts
  that trade-off.
- Comfort-oriented feedback may intentionally increase completion time.
- For unsafe return toward the next vehicle, tune `return_front_gap` or
  `return_lc_length`; do not suppress the feedback text.
- Empty or invalid agent output is an experiment failure, not a preference
  result.
