# Human-in-the-Loop MPC and Path-Planner Calibration

## Objective

The ego vehicle starts behind a fleet of slower cars, overtakes them, follows
the road, and reaches the finish. After watching each CARLA episode, a human
describes the preferred change in ordinary English.

The human preference is the calibration objective. The diagnostic score is
telemetry only. A faster driver may prefer a higher diagnostic score in return
for shorter race time, while a comfort-oriented driver may accept slower
progress for lower steering rate and jerk.

## Agent authority

The agent may change numerical values in only:

- `planner_params.json`, through the `planner_params` response object;
- `mpc_params.json`, through the `mpc_params` response object.

The agent must never generate or rewrite Python source. In particular,
`path_planner.py`, `mpc_controller.py`, `carla_interface.py`,
`simulator.py`, and `train.py` are fixed experiment code.

Every proposed value is checked for type, finiteness, bounds, integer
requirements, and planner invariants before an episode is run. Unknown keys are
ignored. An empty or ineffective proposal is recorded as a `no_change`
iteration and nothing is simulated.
There is no fixed limit on how many parameter keys may change in one
iteration: holistic feedback ("drive smoothly") may legitimately concern
several parameters at once. Change only keys that serve the feedback --
every change is recorded in the iteration log and judged against the
outcome, so unrelated changes cost credibility, not just attributability.

Every parameter is tunable within its hard bounds, including the spacing
margins `acc_safe_d`, `pass_clear_dist`, `return_front_gap` and `obstacle_W`.
Their floors, the runtime safety filter and the no-contact retention gate are
the safety limit; a faster driver may lower them toward the floor, a cautious
one may raise them. Lowering a margin is a legitimate preference, not a
violation -- but the outcome (min body clearance, TTC, contact) is judged.

## Architecture: planner decides, MPC tracks

There is no additional behaviour-planning layer. The existing path-planner
state machine performs the manoeuvre decision:

```text
FOLLOW -> LC_LEFT -> PASS -> LC_RIGHT -> SETTLE -> FOLLOW
```

The planner (`path_planner.py`) owns desired behaviour: the reference path,
speed-vs-corner profile, overtake timing, and the road corridor. The MPC
(`mpc_controller.py`) only tracks the reference the planner hands it, subject
to feasible actuation. Concretely: the planner produces a reference window
`x_ref` (N+1, 6) = `[x_target, y_ref, psi_ref, v_ref, road_lo, road_hi]` for
every control step, already containing the lane-change manoeuvre and the
road-edge bounds (which the MPC enforces as a slack-penalised corridor); the
MPC's only job is to track it well.

The controller does not receive the complete simulated fleet. Its fixed state
is:

```text
x0 = [ego_6, active_target_4, nearest_additional_local_vehicle_4]
```

- indices `0:6`: ego state;
- indices `6:10`: current active overtake target, or NaNs when outside range;
- indices `10:14`: nearest additional locally relevant vehicle, or NaNs.

The additional vehicle is selected dynamically, so it may be a different car
in one episode than another. The local front range grows enough to cover the
actual MPC horizon, maximum trigger distance, and predicted return-gap check.
The fixed MPC then applies obstacle constraints only when a local vehicle can
matter within `N*dt` plus its geometric safety margin.

Full CARLA fleet state is never passed to the planner or MPC. It is recorded
separately by the evaluator only for collision auditing and metrics.

The adjacent-lane reference is a geometric lane-width offset, not a CARLA
lane-marking/lane-availability query. The default route uses the
opposite-direction paved lane for passing: this is a controlled overtaking
experiment, not a general lane-legality planner. Before applying this to maps
with junctions, opposing traffic, or missing adjacent lanes, that geometric
assumption would need real lane-availability checks.

## Generic safe-return rule

Before `PASS` may transition to `LC_RIGHT`, the path planner examines every
vehicle in its local state that is ahead in the original lane. The current gap
must satisfy:

```text
current_gap >= return_front_gap
               + max(ego_speed - vehicle_speed, 0) * predicted_return_time

predicted_return_time = return_ramp / max(ego_speed, 1) + 0.5 s
```

`return_ramp` is the ramp the return will actually run: `return_lc_length`,
lengthened (up to 32 m) when needed to respect `a_lat_max` at the current
speed. The car just passed must also be at least `pass_clear_dist`
(+ `max(vehicle_speed - ego_speed, 0) * predicted_return_time`) behind.

If the nearest next car does not satisfy this condition, the planner remains in
`PASS`. This rule contains no hard-coded actor number and therefore applies
regardless of fleet size. `return_blocked_steps` reports how many control
samples were held in `PASS` by this rule.

## Path planner parameters

`path_planner.py` is fixed code; the state machine above and the geometry/
safety logic below it are what make any parameter combination safe to run.
The agent changes only the bounded values below, via `planner_params.json`.

| Parameter | Hard bounds | Main effect |
|---|---:|---|
| `cruise_speed` | 1–25 m/s | Straight-road target speed. The corner speed profile caps it below this on curves — see `a_lat_max`/`a_long_max`. |
| `trigger_dist` | 11–120 m | Live gap to the target that starts the lane change; larger starts earlier. This is a *preferred minimum* — closing-speed and manoeuvre-clearance checks (`effective_trigger_distance`) can still trigger earlier than the raw value. It does **not** disable overtaking, only shifts when it starts: the FOLLOW approach controller always drives the gap down toward `acc_safe_d`, which sits below `trigger_dist`, so the trigger is always reached. Whether the pass then starts is decided by the corner gate (see `overtake_zone_factor`). |
| `acc_safe_d` | 5–15 m | Following gap the FOLLOW approach controller holds before overtaking. |
| `acc_gain` | 0.05–1.5 | Gap-closing P-gain of the approach controller. |
| `lc_length` | 8–32 m | Outward lane-change ramp arc-length. A FLOOR: the ramp lengthens itself toward 32 m when needed to respect `a_lat_max` at the current speed. Larger = smoother/slower transition. |
| `return_lc_length` | 8–32 m | Return lane-change ramp arc-length. Same self-lengthening rule as `lc_length`. Larger = smoother/slower return, but increases the distance needed to the next car. |
| `pass_clear_dist` | 5–15 m | Clearance behind the passed car required before a return is even considered. |
| `return_front_gap` | 12–30 m | Base predicted gap to the next car before returning (see the safe-return rule above). |
| `a_lat_max` | 2.43–5 m/s² | Lateral-acceleration envelope. Caps BOTH the corner speed profile and the lane-change ramp: larger permits higher corner speed AND a tighter, faster lane change; smaller means the ego slows before the lane change so the ramp stays within the envelope, costing overtake time. The 2.43 floor is a geometry invariant (`MIN_RAMP_ENTRY_SPEED`), not a preference. This is a *reference-generation* cap, not a hard bound on the vehicle's actual/measured lateral acceleration — real tracking still depends on vehicle dynamics. |
| `a_long_max` | 0.2–2.5 m/s² | Speed-profile acceleration/deceleration used when building the corner speed profile. A higher value does not only mean faster acceleration — it also allows later braking into a curve. |
| `overtake_enabled` | 0 or 1 | `0` = FOLLOW-only mode: the ego never leaves FOLLOW regardless of gap/`trigger_dist`. This is the *only* parameter that suppresses overtaking everywhere and unconditionally. The corner gate (`overtake_zone_factor`) only holds a pass back until the road ahead has a long enough straight; on a road with closely spaced bends that can mean following for a long time, but it is not a reliable way to say "never overtake". |
| `overtake_zone_factor` | 0.7–1.5 | Scale on the straight road the **corner gate** requires before an overtake may START. The gate refuses a pass that would run into a bend where the offset (opposing-lane) path's speed cap drops below the lead car's speed — the two recorded collisions were exactly that. `1.0` = the physical estimate (pass travel at cruise speed + return ramp). Below 1 accepts tighter passes on shorter straights — the lever for a driver who wants to go fast and accepts the risk; above 1 waits for more room. The floor of 0.7 means the gate cannot be switched off. On Town01 the first straight (~88 m) is right at the 1.0 estimate, so a fast driver will typically need ≈0.8–0.9 to pass there instead of waiting for the longer segment. |

The fixed invariant `trigger_dist >= 1.5*acc_safe_d` is enforced automatically:
if a proposal breaks it, `trigger_dist` is raised to `1.5*acc_safe_d`. The
spacing margins `acc_safe_d`, `pass_clear_dist` and `return_front_gap` may be
raised or lowered within their bounds (see Agent authority); lower them only
when the driver accepts closer following or an earlier return.

## MPC parameters

`mpc_controller.py` is fixed: a kinematic bicycle model solved with SLSQP over
integer horizon `N`. The agent changes only the numerical cost/horizon values
below, via `mpc_params.json`.

| Parameter | Hard bounds | Main effect |
|---|---:|---|
| `N` | 6–20 integer | Prediction horizon; more preview at higher solver cost. At `dt=0.1s`, horizon time is `N*0.1 s`. |
| `Q_cte` | 5–500 | Cross-track tracking priority — increase for tighter geometric tracking. |
| `Q_psi` | 5–300 | Heading tracking priority — increase together with `Q_cte` for sluggish lane tracking. |
| `Q_v` | 100–5000 | Speed tracking priority — increase relative to `R_acc`/`dR_acc` for poor speed tracking. |
| `R_steer` | 0.1–100 | Steering magnitude penalty — increase to discourage large steering commands. |
| `R_acc` | 0.01–20 | Acceleration/braking magnitude penalty — increase (with `dR_acc`) for harsh acceleration. |
| `dR_steer` | 100–20000 | Steering-rate comfort penalty — increase for jerky steering (optionally also lengthen the planner ramps, `lc_length`/`return_lc_length`). |
| `dR_acc` | 0.1–200 | Jerk comfort penalty — increase for harsh acceleration/braking. |
| `obstacle_W` | 500–20000 | Soft cost applied near a locally relevant vehicle — increase for late local avoidance. Its floor (500) is the safety limit; it may be lowered toward it for a driver who accepts closer passing. |

The steering, acceleration and rate limits are hard constraints; the road
corridor and the obstacle-ellipse clearance are enforced as slack-penalised
(soft) constraints. All of them, and the runtime safety filter, are fixed and
not tunable by the agent. The solver's
real-time budget (`solver_deadline_ms`) is a wall-clock measurement, not an
enforced cutoff — CARLA runs in synchronous mode and waits for the solve, so
no command is dropped merely because solve time exceeds the budget; a high
`solver_deadline_miss_rate` means "reduce `N`", not "the episode is invalid."

## Interpreting qualitative feedback

Change the smallest set of values that serves the human's stated preference —
one key when one lever suffices, several when the feedback genuinely concerns
several — so the outcome stays attributable. Examples:

- "faster" → increase `cruise_speed` or `Q_v`, shorten a lane-change length,
  or start the manoeuvre earlier (larger `trigger_dist`);
- "smoother" / "jerky steering" → increase `dR_steer`/`dR_acc`, or lengthen
  the lane-change ramp (`lc_length`/`return_lc_length`);
- "sluggish lane tracking" → increase `Q_cte`/`Q_psi` relative to `dR_steer`;
- "poor speed tracking" → increase `Q_v` relative to `R_acc`/`dR_acc`;
- "harsh acceleration/braking" → increase `R_acc` or `dR_acc`;
- "solver is too slow" → reduce `N`, within bounds; fixed constraints are
  unaffected;
- "late reaction to the car ahead" / "cuts it close while passing" →
  increase `obstacle_W` (lower it toward its floor only when a driver
  explicitly accepts closer passing);
- "do not return so close to the next car" → increase `return_front_gap`
  (or `return_lc_length`), not weaken MPC tracking;
- "don't overtake / just follow" → set `overtake_enabled: 0` — this is the
  only parameter that reliably suppresses the lane change.

Do not infer that lower diagnostic score is automatically better. Do not
invent an accepted trade-off that the human did not state. Change the
smallest useful set of values so the next episode tests one attributable
hypothesis.

## Hard experiment policy

Human preference may trade task time, tracking accuracy, and comfort, but may
not trade away safety. The retention gate enforces this automatically: a
candidate is **kept** only if

1. the CARLA collision sensor was active;
2. there was no CARLA collision event;
3. the independent footprint check found no body overlap;
4. the ego reached the finish — with any number of overtakes (a user-set time
   cap that ends a clean run early also counts).

An episode that ends early — collision, leaving the route (`far_off_path`),
reversing, an invalid state, or an overtake stalled alongside a car
(`overtake_stalled`) — does not reach the finish and is therefore reverted.

Everything else is measured, not gated: solver feasibility
(`feasibility_rate`, `max_solver_constraint_violation`), road-corridor
violations (`max_road_boundary_violation_m`), comfort and pace. Do not
knowingly propose values that make the controller infeasible or push the car
out of the road corridor, and report a worsening trend in `warnings`. The
actuator, rate, road-corridor and obstacle constraints and the runtime safety
filter are fixed (see above).

Candidates that fail the gate are archived and their parameter files are
rolled back; the retained parameters and metrics — not the failed
candidate's — carry forward to the next proposal. Every attempt, including API
failures, unparseable responses, proposals with no effective change and CARLA
episode failures, is logged for audit; the MEMORY table you receive lists only
the rounds that were actually simulated (kept or reverted).

A baseline that stalls or fails the retention gate is classified as
non-operational. Calibration stops before the agent is consulted because
preference tuning cannot repair an invalid experiment implementation.

## Required response

Return one JSON object with no markdown or surrounding prose:

```json
{
  "planner_params": {},
  "mpc_params": {},
  "reasoning": "one short sentence",
  "hypothesis": "one short sentence",
  "preference_interpretation": {
    "goals": [],
    "accepted_tradeoffs": [],
    "hard_constraints_acknowledged": []
  },
  "confidence": 0.0,
  "warnings": []
}
```

At least one parameter object must contain an effective update (a value that
differs from the current one). There is no fixed limit on the number of keys
(see Agent authority).
