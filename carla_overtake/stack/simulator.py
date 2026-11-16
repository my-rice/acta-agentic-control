"""Closed-loop CARLA oracle for the overtake-the-fleet scenario.

Architecture: at each step, the path planner (path_planner.py, via
carla_interface.plan_reference — fixed CODE, agent-tunable PARAMETERS in
planner_params.json) decides the reference window x_ref from live state;
mpc_controller.py (agent-owned) only tracks it. This file wires the two
together, applies the independent runtime safety filter, and computes
metrics — it never makes lane-change decisions itself.

The diagnostic score is telemetry, not the definition of human preference.
Collision sensing and full-fleet metrics are immutable here. The controller
receives only its fixed local vehicle view (see config.py / carla_interface.py)
and is tuned through bounded JSON parameters rather than generated source code.
"""
import importlib.util
import math
import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Dict, List

import matplotlib
matplotlib.use('Agg')
# Object-oriented API, not pyplot -- see the note in train.py: live_plot.py
# force-switches the global backend to TkAgg, and pyplot figures created after
# that point become Tk-backed even here.
from matplotlib.figure import Figure
import numpy as np

from config import Config
from mpc_controller import BRAKE_RELEASE_SPEED, reference_fallback as _reference_fallback

_carla_interface = None
_live_plotter = None


# ── Interface singleton ───────────────────────────────────────────────────────

def get_carla_interface(cfg: Config):
    global _carla_interface
    if _carla_interface is None:
        from carla_interface import CarlaInterface
        _carla_interface = CarlaInterface(cfg)
        _carla_interface.generate_waypoints()
        _carla_interface.print_waypoint_info()
        print(f'  CARLA interface ready. requested={cfg.n_slow_vehicles} cars, '
              f'lane_width={cfg.lane_width}m')
    return _carla_interface


def cleanup_carla():
    global _carla_interface, _live_plotter
    if _carla_interface is not None:
        _carla_interface.cleanup()
        _carla_interface = None
    if _live_plotter is not None:
        _live_plotter.close()
        _live_plotter = None


def _get_live_plotter(cfg: Config, iteration: int):
    global _live_plotter
    if not getattr(cfg, 'live_plot', False):
        return None
    if _live_plotter is None:
        from live_plot import LivePlotter
        _live_plotter = LivePlotter(cfg, iteration)
    else:
        _live_plotter.set_iteration(iteration)
    return _live_plotter


# ── Controller loader ─────────────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_controller(path: str = 'mpc_controller.py'):
    # Resolve relative to this folder (stack/), not the working directory.
    if not os.path.isabs(path):
        path = os.path.join(_HERE, path)
    spec = importlib.util.spec_from_file_location('_mpc', os.path.abspath(path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MPCController()


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SimResult:
    t: np.ndarray
    X: np.ndarray
    U: np.ndarray
    X_ref: np.ndarray
    solve_times: np.ndarray
    feasible: np.ndarray
    metrics: Dict
    controller_description: str = ''
    overtake_history: np.ndarray = field(default_factory=lambda: np.empty(0))
    active_target_history: np.ndarray = field(default_factory=lambda: np.empty(0))
    safety_override_history: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    solver_violation_history: np.ndarray = field(default_factory=lambda: np.empty(0))
    planner_state_history: List[str] = field(default_factory=list)
    collision_events: List[dict] = field(default_factory=list)
    termination_reason: str = 'unknown'
    fleet_state_history: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0)))
    return_blocked_history: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=bool))


def resolve_lateral_limit(cfg, preference_a_lat_max: float) -> float:
    """Tighter of the hard lateral envelope and the agent's preference.

    There are three lateral-acceleration numbers in play: the physical
    envelope (vehicle_limits.MAX_LATERAL_ACCELERATION), the user's hard
    limit (config.safety_max_lateral_accel_mps2, enforced by
    _runtime_safety_filter), and the agent-tunable preference
    (planner_params.a_lat_max, which shapes the reference and the MPC's own
    dynamics constraint).

    The MPC must plan against the TIGHTEST of the three. That keeps both
    properties that matter: a preference can never loosen a hard limit the
    user configured, and the runtime filter never has to clip a command the
    MPC legitimately planned (which it would if the MPC planned to 4.0 while
    the filter enforced 2.5, fighting an otherwise feasible solve).

    Previously this instead ASSIGNED the preference onto
    cfg.safety_max_lateral_accel_mps2, so a configured hard limit of 2.5 was
    silently replaced by the planner's 4.0 — and because cfg persists across
    iterations, that overwrite stuck for the rest of the session.
    """
    from vehicle_limits import MAX_LATERAL_ACCELERATION
    hard_limit = min(
        float(getattr(cfg, 'safety_max_lateral_accel_mps2',
                      MAX_LATERAL_ACCELERATION)),
        float(MAX_LATERAL_ACCELERATION))
    return min(float(preference_a_lat_max), hard_limit)


def controller_lateral_limit(cfg) -> float:
    """Lateral-acceleration bound for the MPC AND the runtime filter.

    Deliberately the hard envelope, NOT resolve_lateral_limit()'s
    min(preference, hard). path_planner GENERATES the reference to demand up
    to the preference a_lat_max — the corner profile caps speed at exactly
    sqrt(a_lat_max/kappa) and _required_ramp_length sizes the lane-change ramp
    so its peak demand equals a_lat_max. Binding the controller at that same
    value puts the reference exactly on the constraint boundary, leaving no
    authority to correct tracking error: iteration 0 pinned a_lat at exactly
    4.000 for nine consecutive steps of a 13 m/s lane change and the solve went
    infeasible with a residual of 39.1.

    The reference must stay strictly inside what the controller may command.
    The preference still shapes the reference (that is its job); it no longer
    also handcuffs the controller that has to follow it.
    """
    from vehicle_limits import MAX_LATERAL_ACCELERATION
    return min(
        float(getattr(cfg, 'safety_max_lateral_accel_mps2',
                      MAX_LATERAL_ACCELERATION)),
        float(MAX_LATERAL_ACCELERATION))


def _iter_npcs(x_state):
    for idx in range(6, len(x_state)-3, 4):
        values = np.asarray(x_state[idx:idx+4], dtype=float)
        if np.all(np.isfinite(values)):
            yield values


def _runtime_safety_filter(x_state, command, cfg, previous_command=None,
                           lateral_limit=None):
    """Independent longitudinal safety guard over every visible NPC.

    It intentionally does not choose a steering direction. When an imminent
    same-lane conflict is detected it holds the MPC steering request and caps
    longitudinal acceleration at caution or emergency braking.

    `lateral_limit` must be the SAME value the MPC plans against, i.e.
    resolve_lateral_limit(cfg, planner.params.a_lat_max). Passing only the
    hard envelope makes this filter LOOSER than the controller's own
    dynamics_constraint, so it hands back a steering command the next solve
    treats as an infeasible starting point — see
    check_runtime_filter_enforces_mpc_lateral_limit(). None falls back to the
    hard envelope, which is correct only when no preference is in play.
    """
    u = np.asarray(command, dtype=float).copy()
    if u.shape != (2,) or not np.all(np.isfinite(u)):
        previous_steer = (float(previous_command[0])
                          if previous_command is not None
                          and np.asarray(previous_command).shape == (2,)
                          and np.all(np.isfinite(previous_command)) else 0.0)
        u = np.array([previous_steer, cfg.safety_emergency_brake_mps2])
        return u, True, 'invalid command'

    # Fixed physical envelope: parameter changes cannot bypass command bounds
    # or create a one-step steering spike. Emergency braking below may
    # intentionally override the normal acceleration-rate limit.
    from vehicle_limits import acceleration_limit, MAX_LATERAL_ACCELERATION, WHEELBASE
    requested = u.copy()
    ex, ey, psi, speed = map(float, x_state[:4])
    u[0] = float(np.clip(u[0], -cfg.safety_max_steer_rad,
                        cfg.safety_max_steer_rad))
    u[1] = float(np.clip(u[1], cfg.safety_emergency_brake_mps2,
                        min(cfg.safety_max_accel_mps2, float(acceleration_limit(speed)))))
    if previous_command is not None:
        previous = np.asarray(previous_command, dtype=float)
        if previous.shape == (2,) and np.all(np.isfinite(previous)):
            previous = previous.copy()
            # Releasing brake at standstill does not produce the modeled jerk:
            # actual longitudinal speed/acceleration is already clamped by the
            # vehicle. Without this reset, an earlier emergency command takes
            # several steps to release and can seed another infeasible solve.
            steer_step = cfg.safety_max_steer_rate_radps*cfg.dt
            accel_step = cfg.safety_max_jerk_mps3*cfg.dt
            u[0] = float(np.clip(u[0], previous[0]-steer_step,
                                previous[0]+steer_step))
            release_step = accel_step
            if speed < BRAKE_RELEASE_SPEED and previous[1] < 0.0:
                release_step = max(accel_step, -previous[1])
            u[1] = float(np.clip(u[1], previous[1]-accel_step,
                                previous[1]+release_step))
    lat_limit = min(getattr(cfg, 'safety_max_lateral_accel_mps2', MAX_LATERAL_ACCELERATION), MAX_LATERAL_ACCELERATION)
    if lateral_limit is not None:
        lat_limit = min(lat_limit, float(lateral_limit))
    steer_cap = math.atan(lat_limit*WHEELBASE/max(speed*speed, 1.))
    u[0] = float(np.clip(u[0], -steer_cap, steer_cap))
    u[1] = float(np.clip(u[1], cfg.safety_emergency_brake_mps2,
                        min(cfg.safety_max_accel_mps2, float(acceleration_limit(speed)))))
    envelope_override = not np.allclose(u, requested, rtol=0.0, atol=1e-12)

    half_length = 0.5*(cfg.ego_length_m+cfg.npc_length_m)
    emergency = False
    caution = False
    reason = 'actuator envelope' if envelope_override else ''
    for sx, sy, syaw, npc_speed in _iter_npcs(x_state):
        dx, dy = sx-ex, sy-ey
        longitudinal = dx*math.cos(psi) + dy*math.sin(psi)
        lateral = dx*math.sin(psi) - dy*math.cos(psi)
        if longitudinal <= 0.0 or abs(lateral) > cfg.safety_same_lane_half_width_m:
            continue
        body_gap = longitudinal-half_length
        npc_along = npc_speed*math.cos(syaw-psi)
        closing = speed-npc_along
        ttc = body_gap/closing if closing > 0.1 and body_gap > 0.0 else math.inf
        if body_gap <= cfg.safety_min_body_gap_m or ttc <= cfg.safety_emergency_ttc_s:
            emergency = True
            reason = f'emergency gap={body_gap:.2f}m ttc={ttc:.2f}s'
            break
        if ttc <= cfg.safety_caution_ttc_s:
            caution = True
            reason = f'caution ttc={ttc:.2f}s'

    if emergency:
        u[1] = min(float(u[1]), cfg.safety_emergency_brake_mps2)
    elif caution:
        u[1] = min(float(u[1]), cfg.safety_caution_brake_mps2)
    return u, envelope_override or emergency or caution, reason


# ── Main simulation ───────────────────────────────────────────────────────────

def run_simulation(sim_cfg: Config,
                   controller_path: str = 'mpc_controller.py',
                   verbose: bool = False,
                   iteration: int = 0,
                   plots_dir: str = 'plots') -> SimResult:
    dt = float(sim_cfg.dt)
    interface = get_carla_interface(sim_cfg)
    controller = _load_controller(controller_path)
    horizon = int(getattr(controller, 'N', 10))
    live = _get_live_plotter(sim_cfg, iteration)
    live_every = max(int(getattr(sim_cfg, 'live_plot_every_steps', 5)), 1)

    import path_planner as pp
    interface.apply_planner_params(pp.load_params())
    # The reference is generated to demand up to planner a_lat_max; the
    # controller is bounded ABOVE that so it can correct tracking error.
    controller.a_lat_max = controller_lateral_limit(sim_cfg)
    # The runtime filter must clamp steering to this same value, or it returns
    # commands the controller's own dynamics_constraint rejects.
    lateral_limit = controller.a_lat_max
    print(f'  Lateral: reference demands <= '
          f'{resolve_lateral_limit(sim_cfg, interface.planner.params.a_lat_max):.2f}'
          f' m/s², controller/filter bounded at {lateral_limit:.2f} m/s² '
          f'(margin {lateral_limit/max(interface.planner.params.a_lat_max, 1e-9):.2f}x)')
    interface.set_local_prediction_horizon(horizon*dt)
    interface.reset(initial_speed=sim_cfg.initial_speed)

    route_length = float(interface._race_arc[-1])
    # Budget the episode for the SLOWEST thing on the road, not for cruise
    # speed. Sized from cruise_speed (16 m/s -> ~110 s on Town01) the budget
    # expired before a car that simply followed the fleet (5.7 m/s -> 141 s)
    # could reach the finish, so "just follow, don't overtake" -- a perfectly
    # legitimate cautious preference -- was always cut off by the time limit
    # and then rejected as "not completed". A fast run still ends the moment
    # it reaches the finish; the extra budget costs nothing there.
    cruise = max(float(interface.planner.params.cruise_speed), 1.0)
    slowest = max(float(getattr(sim_cfg, 'slow_speed_min', cruise) or cruise), 1.0)
    pace = min(cruise, slowest)
    route_budget_s = (sim_cfg.route_time_factor*route_length/pace
                      + sim_cfg.route_time_margin_s)
    steps = max(int(sim_cfg.episode_steps), int(math.ceil(route_budget_s/dt)))
    # User-entered hard stop (config.max_episode_s, GUI "Stop after"). It can
    # only SHORTEN the run; 0 disables it. Recorded separately from the
    # route-budget time limit so a cut-short episode is distinguishable.
    user_cap_s = float(getattr(sim_cfg, 'max_episode_s', 0.0) or 0.0)
    user_capped = False
    if user_cap_s > 0.0:
        cap_steps = max(int(round(user_cap_s/dt)), 1)
        if cap_steps < steps:
            steps = cap_steps
            user_capped = True
    t = np.arange(steps)*dt
    state_dim = 14
    fleet_dim = 4*len(interface.slow_vehicles)

    X_hist = np.full((steps, state_dim), np.nan)
    fleet_hist = np.full((steps, fleet_dim), np.nan)
    U_hist = np.zeros((steps, 2))
    X_ref_hist = np.zeros((steps, 6))
    solve_times = np.zeros(steps)
    feasible = np.zeros(steps, dtype=bool)
    overtakes = np.zeros(steps, dtype=int)
    active_targets = np.full(steps, -1, dtype=int)
    safety_overrides = np.zeros(steps, dtype=bool)
    return_blocked = np.zeros(steps, dtype=bool)
    solver_violations = np.full(steps, np.nan)
    planner_states = []
    u_prev = np.zeros(2)
    worst_violation = 0.0
    worst_violation_info = None
    stalled_alongside_steps = 0
    # Slack telemetry: how much the soft corridor / clearance had to give.
    max_road_slack = 0.0
    max_clearance_slack = 0.0
    slack_active_steps = 0
    worst_unslacked = 0.0
    frame_indices = []
    frame_interval = getattr(sim_cfg, 'frame_interval_steps', 20)
    want_video = getattr(sim_cfg, 'save_frames', False)
    termination_reason = 'time_limit'

    recording_active = False
    if getattr(sim_cfg, 'record_carla_log', False):
        os.makedirs(plots_dir, exist_ok=True)
        log_path = os.path.join(plots_dir, f'episode_{iteration:03d}.log')
        recording_active = interface.start_recording(log_path)

    k = 0
    try:
        for k in range(steps):
            x_state = interface.get_state()
            if len(x_state) != state_dim:
                raise RuntimeError(f'state dimension changed: {len(x_state)} != {state_dim}')
            X_hist[k] = x_state
            if fleet_dim:
                fleet_hist[k] = interface.get_fleet_state()
            x_ref = interface.plan_reference(x_state, horizon, dt)
            X_ref_hist[k] = x_ref[0]
            return_blocked[k] = bool(interface.planner._return_blocked)
            planner_states.append(str(interface.planner._lc_state))
            overtakes[k] = int(interface.n_overtakes_completed)
            active_targets[k] = (-1 if interface._active_idx is None
                                 else int(interface._active_idx))

            if want_video and k % frame_interval == 0:
                frame_indices.append(k)

            started = time.perf_counter()
            try:
                proposed_u, cost = controller.solve(x_state, x_ref, u_prev, dt)
            except Exception as exc:
                if verbose:
                    print(f'  k={k}: solver error: {exc}')
                proposed_u = _reference_fallback(x_state, x_ref)
                cost = math.inf
            solve_times[k] = time.perf_counter()-started

            try:
                finite_cost = math.isfinite(float(cost))
            except (TypeError, ValueError, OverflowError):
                finite_cost = False
            status = getattr(controller, 'last_status', {}) or {}
            if not isinstance(status, dict):
                status = {}
            solver_ok = bool(status.get('success', finite_cost))
            try:
                violation = float(status.get(
                    'max_violation', 0.0 if solver_ok else math.inf))
            except (TypeError, ValueError, OverflowError):
                violation = math.inf
            if not math.isfinite(violation):
                violation = math.inf
            solver_violations[k] = violation
            if violation > worst_violation:
                worst_violation = violation
                worst_violation_info = (
                    k, str(status.get('violated_constraint', '?')),
                    str(status.get('message', ''))[:60])
            feasible[k] = bool(finite_cost and solver_ok and violation <= 1e-4)
            try:
                s_road = float(status.get('slack_road', 0.0))
                s_clr = float(status.get('slack_clearance', 0.0))
                s_need = float(status.get('unslacked_violation', 0.0))
            except (TypeError, ValueError):
                s_road = s_clr = s_need = 0.0
            if math.isfinite(s_road): max_road_slack = max(max_road_slack, s_road)
            if math.isfinite(s_clr): max_clearance_slack = max(max_clearance_slack, s_clr)
            if math.isfinite(s_need): worst_unslacked = max(worst_unslacked, s_need)
            if (math.isfinite(s_road) and s_road > 1e-3) or (math.isfinite(s_clr) and s_clr > 1e-3):
                slack_active_steps += 1
            if not feasible[k]:
                # Hold steering and ramp acceleration toward neutral. The
                # independent TTC/gap guard below still commands emergency
                # braking when there is an actual local collision threat.
                proposed_u = _reference_fallback(x_state, x_ref)

            applied_u, overridden, why = _runtime_safety_filter(
                x_state, proposed_u, sim_cfg, previous_command=u_prev,
                lateral_limit=lateral_limit)
            safety_overrides[k] = overridden or not feasible[k]
            U_hist[k] = applied_u
            interface.apply_control(float(applied_u[0]), float(applied_u[1]))
            interface.tick()
            u_prev = applied_u

            if live is not None and (k % live_every == 0):
                live.update(t[:k+1], X_hist[:k+1], U_hist[:k+1], X_ref_hist[:k+1],
                           solve_times[:k+1], planner_states, overtakes[:k+1])

            if interface.collision_occurred:
                termination_reason = 'collision'
                if verbose:
                    print(f'  k={k}: CARLA collision event')
                break
            if not np.all(np.isfinite(x_state[:6])):
                termination_reason = 'invalid_state'; break
            if x_state[3] < -0.5:
                termination_reason = 'reversed'; break
            wps, idx = interface.waypoints, interface.planner._wp_idx
            nearby = [math.hypot(wps[i][0]-x_state[0], wps[i][1]-x_state[1])
                      for i in range(max(0, idx-5), min(len(wps), idx+5))]
            if nearby and min(nearby) > max(15.0, float(x_state[3])*0.5):
                termination_reason = 'far_off_path'; break
            # Stalled overtake: parked alongside the target in the opposing
            # lane with no way past. See config.overtake_stall_abort_s.
            if str(interface.planner._lc_state) == 'PASS' and np.isfinite(x_state[6]):
                _hx, _hy = math.cos(x_state[2]), math.sin(x_state[2])
                _long_gap = ((x_state[6]-x_state[0])*_hx
                             + (x_state[7]-x_state[1])*_hy)
                if abs(_long_gap) <= float(getattr(sim_cfg, 'overtake_stall_gap_m', 6.0)):
                    stalled_alongside_steps += 1
                else:
                    stalled_alongside_steps = 0
            else:
                stalled_alongside_steps = 0
            if (stalled_alongside_steps*dt
                    >= float(getattr(sim_cfg, 'overtake_stall_abort_s', 12.0))):
                termination_reason = 'overtake_stalled'
                if verbose:
                    print(f'  k={k}: stalled alongside target for '
                          f'{stalled_alongside_steps*dt:.1f}s, aborting')
                break
            if interface.race_finished:
                termination_reason = 'finished'; break
            if interface.finish_reached:
                termination_reason = 'finish_without_all_overtakes'; break
            if verbose and k % 50 == 0:
                print(f'  k={k:4d} vx={x_state[3]:.1f} '
                      f'overtakes={interface.n_overtakes_completed}/'
                      f'{len(interface.slow_vehicles)} override={why or "none"}')
    finally:
        if recording_active:
            interface.stop_recording()
            print(f'  CARLA recording: {log_path}')

    if termination_reason == 'time_limit' and user_capped:
        termination_reason = 'time_limit_user'
    end = k+1
    if live is not None:
        live.update(t[:end], X_hist[:end], U_hist[:end], X_ref_hist[:end],
                   solve_times[:end], planner_states, overtakes[:end])
    if want_video and frame_indices:
        try:
            _render_topdown_video(X_hist[:end], U_hist[:end], t[:end],
                                  frame_indices, interface.waypoints,
                                  sim_cfg, plots_dir, iteration)
        except Exception as exc:
            print(f'  Episode video skipped: {exc}')

    progress = float(interface._race_arc[min(interface.planner._wp_idx,
                                              len(interface._race_arc)-1)]
                     / max(interface._race_arc[-1], 1e-9))
    if worst_violation_info is not None and worst_violation > 1e-4:
        k_w, blk, msg = worst_violation_info
        print(f'  Worst solver violation {worst_violation:.6f} at step {k_w} '
              f'(t={k_w*dt:.1f}s), binding constraint: {blk} | {msg}')

    if slack_active_steps:
        print(f'  Slack used on {slack_active_steps} steps: road max {max_road_slack:.3f} m, '
              f'clearance max {max_clearance_slack:.3f}, worst unslacked residual {worst_unslacked:.4f}')
    _tb = int(getattr(interface.planner, '_trigger_block_count', 0))
    if _tb:
        print(f'  Overtake start held {_tb} steps by the corner gate: '
              f"{getattr(interface.planner, '_trigger_blocked_reason', '')}")
    metrics = _compute_metrics(
        t[:end], X_hist[:end], fleet_hist[:end], U_hist[:end], X_ref_hist[:end],
        solve_times[:end], feasible[:end], solver_violations[:end], sim_cfg,
        n_slow_vehicles=len(interface.slow_vehicles),
        overtakes_completed=interface.n_overtakes_completed,
        race_finished=interface.race_finished,
        race_finish_t=interface.race_finish_t,
        route_progress_fraction=progress,
        collision_events=list(interface.collision_events),
        collision_sensor_available=interface.collision_sensor_available,
        finish_reached=interface.finish_reached,
        safety_overrides=safety_overrides[:end],
        return_blocked=return_blocked[:end],
        termination_reason=termination_reason)

    metrics['reset_report'] = dict(interface.last_reset_report)
    metrics['worst_solver_constraint'] = worst_violation_info
    metrics['max_road_slack_m'] = float(max_road_slack)
    metrics['max_clearance_slack'] = float(max_clearance_slack)
    metrics['slack_active_rate'] = float(slack_active_steps/max(end, 1))
    metrics['max_unslacked_violation'] = float(worst_unslacked)
    metrics['overtake_trigger_blocked_steps'] = int(getattr(interface.planner, '_trigger_block_count', 0))
    metrics['overtake_trigger_blocked_reason'] = str(getattr(interface.planner, '_trigger_blocked_reason', ''))

    try:
        description = controller.description()
    except Exception:
        description = type(controller).__name__
    return SimResult(
        t=t[:end], X=X_hist[:end], U=U_hist[:end], X_ref=X_ref_hist[:end],
        solve_times=solve_times[:end], feasible=feasible[:end], metrics=metrics,
        controller_description=description,
        overtake_history=overtakes[:end],
        active_target_history=active_targets[:end],
        safety_override_history=safety_overrides[:end],
        solver_violation_history=solver_violations[:end],
        planner_state_history=planner_states[:end],
        collision_events=list(interface.collision_events),
        termination_reason=termination_reason,
        fleet_state_history=fleet_hist[:end],
        return_blocked_history=return_blocked[:end])


def _fleet_safety_metrics(X, fleet_X, cfg, collision_events):
    min_center = math.inf
    min_clearance = math.inf
    min_ttc = math.inf
    proxy_overlap = False
    half_length = 0.5*(cfg.ego_length_m+cfg.npc_length_m)
    half_width = 0.5*(cfg.ego_width_m+cfg.npc_width_m)
    for row, fleet_row in zip(X, fleet_X):
        ex, ey, psi, speed = map(float, row[:4])
        for idx in range(0, len(fleet_row)-3, 4):
            values = np.asarray(fleet_row[idx:idx+4], dtype=float)
            if not np.all(np.isfinite(values)):
                continue
            sx, sy, syaw, npc_speed = values
            dx, dy = sx-ex, sy-ey
            center = math.hypot(dx, dy)
            lon = dx*math.cos(psi)+dy*math.sin(psi)
            lat = dx*math.sin(psi)-dy*math.cos(psi)
            lon_clear = abs(lon)-half_length
            lat_clear = abs(lat)-half_width
            clearance = math.hypot(max(lon_clear, 0.0), max(lat_clear, 0.0))
            if lon_clear < 0.0 and lat_clear < 0.0:
                clearance = 0.0
                proxy_overlap = True
            min_center = min(min_center, center)
            min_clearance = min(min_clearance, clearance)
            if 0.0 < lon and abs(lat) <= cfg.safety_same_lane_half_width_m:
                closing = speed-npc_speed*math.cos(syaw-psi)
                if closing > 0.1:
                    min_ttc = min(min_ttc, max(lon-half_length, 0.0)/closing)
    return {
        'min_dist_slow_m': float(min_center if math.isfinite(min_center) else -1.0),
        'min_body_clearance_m': float(min_clearance if math.isfinite(min_clearance) else -1.0),
        'min_same_lane_ttc_s': float(min_ttc if math.isfinite(min_ttc) else 999.0),
        'collision_proxy': float(proxy_overlap),
        'collision_count': int(len(collision_events)),
    }


def _compute_metrics(t, X, fleet_X, U, X_ref, solve_times, feasible,
                     solver_violations, cfg, n_slow_vehicles,
                     overtakes_completed, race_finished, race_finish_t,
                     route_progress_fraction, collision_events,
                     collision_sensor_available, finish_reached,
                     safety_overrides, return_blocked,
                     termination_reason) -> Dict:
    n = len(X)
    dx, dy, yaw_ref = X[:, 0]-X_ref[:, 0], X[:, 1]-X_ref[:, 1], X_ref[:, 2]
    cte = dx*np.sin(yaw_ref)-dy*np.cos(yaw_ref)
    rms_cte = float(np.sqrt(np.mean(cte**2))) if n else 0.0
    road_violation = np.maximum.reduce([
        X_ref[:, 4]-cte, cte-X_ref[:, 5], np.zeros_like(cte)]) if n else np.zeros(1)
    max_road_violation = float(np.max(road_violation))
    rms_speed = float(np.sqrt(np.mean((X[:, 3]-X_ref[:, 3])**2))) if n else 0.0
    steer_rate = np.diff(U[:, 0])/cfg.dt if len(U) > 1 else np.empty(0)
    jerk = np.diff(U[:, 1])/cfg.dt if len(U) > 1 else np.empty(0)
    rms_steer_rate = float(np.sqrt(np.mean(steer_rate**2))) if len(steer_rate) else 0.0
    rms_jerk = float(np.sqrt(np.mean(jerk**2))) if len(jerk) else 0.0
    ctrl_smooth = float(np.sqrt(np.mean(np.diff(U, axis=0)**2))) if len(U) > 1 else 0.0
    safety = _fleet_safety_metrics(X, fleet_X, cfg, collision_events)
    violations = np.asarray(solver_violations, dtype=float)
    max_violation = (float(np.max(violations))
                     if len(violations) and np.all(np.isfinite(violations))
                     else math.inf)
    if not math.isfinite(max_violation):
        max_violation = 1e9

    ax_error = np.diff(X[:, 3])/cfg.dt - U[:-1, 1] if n > 1 else np.empty(0)
    ax_error = ax_error[np.isfinite(ax_error)]
    overtake_frac = overtakes_completed/max(1, n_slow_vehicles)
    solve_ms = np.asarray(solve_times, dtype=float)*1e3
    deadline_ms = float(getattr(cfg, 'solver_deadline_ms', 100.0))
    # Compatibility telemetry only. Human preference, not this scalar, selects
    # the desired speed/comfort trade-off. Safety failures dominate it.
    diagnostic = (1000.0*float(bool(collision_events) or safety['collision_proxy'] > 0.5)
                  + 60.0*(1.0-overtake_frac)
                  + (0.0 if race_finished else 60.0)
                  + max(0.0, 0.5-safety['min_body_clearance_m'])*100.0
                  + max(0.0, 1.5-safety['min_same_lane_ttc_s'])*50.0
                  + 500.0*max_road_violation
                  + 2.0*rms_cte + 0.5*ctrl_smooth
                  + 200.0*(1.0-float(np.mean(feasible))))
    return {
        'n_slow_vehicles': int(n_slow_vehicles),
        'overtakes_completed': int(overtakes_completed),
        'race_finished': float(race_finished),
        'finish_reached': float(finish_reached),
        'race_time_s': float(race_finish_t) if race_finish_t is not None else -1.0,
        'episode_time_s': float(t[-1]+cfg.dt) if len(t) else 0.0,
        'route_progress_fraction': float(route_progress_fraction),
        'termination_reason': termination_reason,
        **safety,
        'collision_sensor_available': float(collision_sensor_available),
        'rms_cross_track_err': rms_cte,
        'max_road_boundary_violation_m': max_road_violation,
        'rms_speed_err': rms_speed,
        'ax_tracking_rms_m_s2': float(np.sqrt(np.mean(ax_error**2))) if len(ax_error) else None,
        'ax_tracking_bias_m_s2': float(np.mean(ax_error)) if len(ax_error) else None,
        'mean_ego_speed_mps': float(np.mean(np.maximum(X[:, 3], 0.0))) if n else 0.0,
        'max_ego_speed_mps': float(np.max(np.maximum(X[:, 3], 0.0))) if n else 0.0,
        'control_smoothness': ctrl_smooth,
        'rms_steer_rate_radps': rms_steer_rate,
        'rms_jerk_mps3': rms_jerk,
        'avg_solve_time_ms': float(np.mean(solve_ms)) if n else 0.0,
        'peak_solve_time_ms': float(np.max(solve_ms)) if n else 0.0,
        'solver_deadline_miss_rate': float(np.mean(solve_ms > deadline_ms)) if n else 0.0,
        'feasibility_rate': float(np.mean(feasible)) if n else 0.0,
        'solver_failure_count': int(np.sum(~feasible)) if n else 0,
        'max_solver_constraint_violation': max_violation,
        'safety_override_rate': float(np.mean(safety_overrides)) if n else 0.0,
        'return_blocked_steps': int(np.sum(return_blocked)),
        'return_blocked_rate': float(np.mean(return_blocked)) if n else 0.0,
        'hard_safety_pass': float(
            collision_sensor_available
            and not collision_events
            and safety['collision_proxy'] < 0.5
            and float(np.mean(feasible)) >= 1.0-1e-12
            and max_violation <= 1e-4
            and max_road_violation <= 0.05),
        'diagnostic_score': float(diagnostic),
        'composite_score': float(diagnostic),
    }


def metrics_summary(metrics: Dict) -> str:
    lines = []
    for k, v in metrics.items():
        lines.append(f"  {k:<28}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return '\n'.join(lines)


# ── Matplotlib top-down episode video (no camera, no crash) ─────────────────

def _write_video(png_paths: list, out_path: str, fps: int, is_mp4: bool):
    """Encode PNGs into out_path. Returns True on success. mp4 needs the
    imageio-ffmpeg plugin (pip install imageio-ffmpeg); falls back to
    reporting the missing dependency rather than crashing the episode."""
    import imageio
    frames = [imageio.v2.imread(p) for p in png_paths]
    if is_mp4:
        # macro_block_size=None: don't pad our tiny odd-sized frames up to
        # the next multiple of 16 — keeps the resolution exactly as rendered.
        with imageio.get_writer(out_path, fps=fps, format='FFMPEG',
                                macro_block_size=None, quality=4) as w:
            for fr in frames:
                w.append_data(fr[..., :3])   # drop alpha; ffmpeg wants RGB
    else:
        imageio.mimsave(out_path, frames, fps=fps, loop=0)
    kb = os.path.getsize(out_path) // 1024
    print(f"  video: {out_path}  ({len(frames)} frames @ {fps}fps, {kb}KB)")
    return True


def _render_topdown_video(X, U, t, frame_indices, waypoints, cfg,
                          plots_dir: str, iteration: int):
    """
    Render top-down 2D frames from recorded state history into a low-res,
    low-memory video for this iteration, saved alongside the PNG dashboard
    in plots_dir. Runs AFTER the episode — zero CARLA interaction, zero
    crash risk (this is why it's not a live in-sim camera capture).

    Each frame (video_width×video_height px, default 160×120, ~8KB as a
    PNG) shows: ego (blue dot + arrow), active target (green dot + arrow),
    road waypoints, HUD: time / speed / gap. The view is ego-centred in
    both X and Y (not just Y) so it stays correct for any road heading,
    not only North/South.

    cfg.video_format selects the container: 'mp4' (default, far smaller
    than a GIF at the same quality — needs `pip install imageio-ffmpeg`),
    'gif' (imageio alone, no extra dependency), or 'both'. If mp4 encoding
    fails (plugin missing), falls back to gif automatically.

    cfg.keep_frame_pngs (default False): the per-frame PNGs are deleted
    after encoding succeeds, so plots_dir accumulates one small video file
    per iteration instead of one folder of loose PNGs per iteration.
    """
    fps = getattr(cfg, 'video_fps', 4)
    vw  = getattr(cfg, 'video_width', 160)
    vh  = getattr(cfg, 'video_height', 120)
    vw -= vw % 2; vh -= vh % 2   # libx264 requires even width/height
    fmt = getattr(cfg, 'video_format', 'mp4')

    frames_dir = os.path.join(plots_dir, f'frames_{iteration:03d}')
    os.makedirs(frames_dir, exist_ok=True)
    png_paths = []

    for fi, k in enumerate(frame_indices):
        if k >= len(X):
            break

        ex, ey   = float(X[k, 0]), float(X[k, 1])
        eyaw     = float(X[k, 2])
        evx      = float(X[k, 3])
        has_target = not np.isnan(X[k, 6])

        # Ego-centred window in both axes — correct for any road heading.
        half = 50
        x_lo, x_hi = ex - half, ex + half
        y_lo, y_hi = ey - half, ey + half

        fig = Figure(figsize=(vw/100, vh/100), dpi=100)
        ax  = fig.add_axes([0, 0, 1, 1])   # fills the whole canvas, no margins
        ax.set_facecolor('#12121e')
        fig.patch.set_facecolor('#12121e')

        # Road waypoints (clipped to window)
        wp_xs = [wp[0] for wp in waypoints if y_lo <= wp[1] <= y_hi and x_lo <= wp[0] <= x_hi]
        wp_ys = [wp[1] for wp in waypoints if y_lo <= wp[1] <= y_hi and x_lo <= wp[0] <= x_hi]
        if wp_xs:
            ax.plot(wp_xs, wp_ys, '--', color='#4caf50', lw=0.8,
                    alpha=0.7, zorder=1)

        arrow = 3.0

        def draw_v(vx_p, vy_p, yaw, col, spd):
            ax.scatter([vx_p], [vy_p], c=col, s=25, zorder=5)
            ax.annotate('', xy=(vx_p + arrow*math.cos(yaw),
                                vy_p + arrow*math.sin(yaw)),
                        xytext=(vx_p, vy_p),
                        arrowprops=dict(arrowstyle='->', color=col, lw=1.0),
                        zorder=5)
            ax.text(vx_p + 0.2, vy_p, f'{spd:.1f}',
                    color=col, fontsize=4, zorder=6)

        draw_v(ex, ey, eyaw, '#4fc3f7', evx)

        if has_target:
            sv = float(X[k, 9])
            draw_v(X[k,6], X[k,7], X[k,8], '#81c784', sv)
            d_s = math.hypot(ex-X[k,6], ey-X[k,7])
            ax.text(0.02, 0.08, f'd={d_s:.0f}m',
                    transform=ax.transAxes, color='#81c784', fontsize=4)

        steer_d = math.degrees(float(U[k, 0])) if k < len(U) else 0.0
        ax.set_title(f'i{iteration}|t={t[k]:.0f}s|{evx:.1f}m/s|'
                     f'δ={steer_d:+.0f}°',
                     color='white', fontsize=4, pad=1)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_hi, y_lo)   # inverted: north up
        ax.axis('off')

        png = os.path.join(frames_dir, f'frame_{fi:04d}.png')
        fig.savefig(png, dpi=100, facecolor=fig.get_facecolor())
        png_paths.append(png)

    if not png_paths:
        return

    made_any = False
    try:
        import imageio  # noqa: F401 (import check before touching disk)
    except ImportError:
        print("  pip install imageio   (episode video skipped, PNGs kept in",
              frames_dir, ")")
        return

    if fmt in ('mp4', 'both'):
        try:
            _write_video(png_paths, os.path.join(plots_dir, f'episode_{iteration:03d}.mp4'),
                        fps, is_mp4=True)
            made_any = True
        except Exception as e:
            print(f"  mp4 skipped ({e}); pip install imageio-ffmpeg for mp4 output")
            if fmt == 'mp4':
                fmt = 'gif'   # fall back so the iteration still gets a video

    if fmt in ('gif', 'both'):
        try:
            _write_video(png_paths, os.path.join(plots_dir, f'episode_{iteration:03d}.gif'),
                        fps, is_mp4=False)
            made_any = True
        except Exception as e:
            print(f"  gif error: {e}")

    if made_any and not getattr(cfg, 'keep_frame_pngs', False):
        shutil.rmtree(frames_dir, ignore_errors=True)
