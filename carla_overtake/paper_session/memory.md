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
| 1 | 0.54 (-0.04) | 2/2 | KEPT | 40.8s | 8.61 | 3.052 | 3.31 | 0.175 | 0.21 | Keep a bigger gap to the car in front before you decide to pass. | Raised the following gap held before passing and the trigger gap so the pass starts from a larger distance to the lead car. [planner: acc_safe_d=13, return_lc_length=24, trigger_dist=19.5] | mean speed 8.88->8.61 (-3%); time 39.5->40.8 (+3%) |
| 2 | 0.54 (+0.01) | 2/2 | KEPT | 41.1s | 8.55 | 3.275 | 3.32 | 0.177 | 0.21 | Only overtake when there is plenty of room; otherwise just follow. | Raised the corner-gate straight-road requirement so a pass only starts when the clear straight is comfortably longer than the physical estimate. [planner: overtake_zone_factor=1.3] | time 40.8->41.1 (+1%) |
| 3 | 0.42 (-0.12) | 2/2 | KEPT | 38.2s | 9.18 | 1.258 | 2.77 | 0.166 | 0.16 | Return to my lane only when you are well clear of the car you passed. | Feedback targets clearance behind the passed car before returning, so I raised pass_clear_dist from 10 to 14 m. [planner: pass_clear_dist=14] | mean speed 8.55->9.18 (+7%); time 41.1->38.2 (-7%) |
| 4 | 0.38 (-0.04) | 2/2 | KEPT | 43.7s | 8.01 | 1.144 | 2.53 | 0.159 | 0.15 | drive slow, you may take longer. | Human asked to drive slow and accepts longer time, so I lowered cruise_speed from 16 to 11 m/s. [planner: cruise_speed=11] | jerk 2.77->2.53 (-9%); steer rate 0.166->0.159 (-4%); speed err 1.26->1.14 (-9%); mean speed 9.18->8.01 (-13%); time 38.2->43.7 (+14%) |
| 5 | 0.48 (+0.10) | 2/2 | KEPT | 44.9s | 7.84 | 1.302 | 2.24 | 0.175 | 0.20 | reduce jek and  reduce steering oscillations | Raised the MPC steering-rate and jerk penalties to damp steering oscillation and smooth acceleration, as the human asked. [MPC: dR_steer=12000, dR_acc=90] | jerk 2.53->2.24 (-11%); smooth 0.179->0.159 (-11%); steer rate 0.159->0.175 (+10%); speed err 1.14->1.3 (+14%); time 43.7->44.9 (+3%) |

## Interpretation reminders

- Faster and less smooth can be preferred when the human explicitly accepts
  that trade-off.
- Comfort-oriented feedback may intentionally increase completion time.
- For unsafe return toward the next vehicle, tune `return_front_gap` or
  `return_lc_length`; do not suppress the feedback text.
- Empty or invalid agent output is an experiment failure, not a preference
  result.
