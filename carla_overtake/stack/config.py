"""
config.py — Scenario configuration: CARLA connection, ego/fleet setup, route,
episode budget, the immutable runtime safety envelope, and video/recording
options.

This is the ONE place a user should look to change the scenario or its hard
constraint bounds. It is NOT agent-tunable — the agent only ever writes
planner_params.json / mpc_params.json (see program.md). Everything here is
either infrastructure (CARLA connection, spawn points) or a hard safety
envelope that human preference may not trade away.
"""

from dataclasses import dataclass

from vehicle_limits import MAX_ACCELERATION, MIN_ACCELERATION, MAX_LATERAL_ACCELERATION


@dataclass
class Config:
    # ── CARLA connection ──────────────────────────────────────────────────────
    carla_host    : str   = 'localhost'
    carla_port    : int   = 2000
    carla_timeout : float = 60.0
    carla_map     : str   = 'Town01'

    # Remove tagged actors left by this project. Reject unmanaged traffic
    # instead of silently ignoring it in the controller's local fleet view.
    purge_stale_actors : bool = True

    # ── Ego vehicle ───────────────────────────────────────────────────────────
    vehicle_blueprint : str   = 'vehicle.lincoln.mkz_2020'
    spawn_point_idx   : int   = 20     # range [0,254]; planner/metrics are heading-
                                       # general, so any spawn works (falls back to
                                       # the next free point if occupied)

    dt            : float = 0.1
    episode_steps : int   = 300        # floor; simulator.py also derives a
                                        # route-length-based minimum and uses
                                        # whichever is larger
    max_episode_s : float = 0.0         # [s] HARD stop entered by the user
                                        # (GUI "Stop after"). 0 = no cap; the
                                        # route-derived budget applies. If the
                                        # cap cuts the run before the finish,
                                        # termination_reason='time_limit_user'
                                        # and the retention gate judges it on
                                        # overtakes completed alone.
    initial_speed : float = 4.0         # [m/s]
    reference_speed: float = 12.0       # [m/s] SEED ONLY for the agent-tunable
                                        # planner param `cruise_speed`
                                        # (planner_params.json), and only if
                                        # that file does not exist yet. After
                                        # that the params file wins and this
                                        # value is inert (also used verbatim
                                        # in one calibration log line).

    # ── Road geometry ────────────────────────────────────────────────────────
    # Lateral offsets are computed as a perpendicular projection relative to
    # each waypoint's own local heading (see carla_interface.py), not a fixed
    # world-X shift, so this generalises to any road heading.
    lane_width       : float = 3.5    # [m]
    waypoint_spacing : float = 2.0    # [m] fallback segment length used before
                                      # real (non-uniform) segment lengths are
                                      # measured from route geometry

    # ── Longitudinal actuation ────────────────────────────────────────────────
    # Adds an estimated resistance feed-forward before pedal mapping.
    # This is not an identified inverse vehicle model and does not guarantee
    # acceleration tracking or constant speed at ax=0. Check ax_tracking_*.
    long_accel_feedforward : bool = True

    # ── Route: start → finish along the REAL road network ───────────────────
    # Built from CARLA's map topology between two spawn points (see
    # carla_interface.py). Follows actual roads/turns for the whole route.
    race_start_spawn_idx : int   = 20     # ego (and route) start
    race_end_spawn_idx   : int   = 100    # route end / finish line
                                          # Pick two spawn points far apart;
                                          # run `python train.py --spawn-points`
                                          # once to see the options.
    route_sampling_m     : float = 2.0    # [m] topology-route waypoint spacing
    finish_radius_m       : float = 15.0   # [m] arc-length-from-end margin
                                          # counted as "reached the finish"

    # ── Slow-vehicle FLEET — ego starts LAST, behind all n of them ───────────
    slow_vehicle_blueprint : str   = 'vehicle.tesla.model3'
    n_slow_vehicles           : int   = 2    # [5,6] per the task
    first_gap_m                : float = 10.0  # [m] nearest car's gap ahead of ego
    slow_spacing_m              : float = 80.0  # [m] mean arc-length gap between
                                                # consecutive cars along the route
    slow_spacing_jitter_m        : float = 20.0  # [m] +/- randomised on top of the mean
    slow_speed_min               : float = 4.0   # [m/s] slowest car in the fleet
    slow_speed_max               : float = 8.0   # [m/s] fastest car in the fleet
                                                # (still well under cruise_speed,
                                                # or the ego could never catch up)
    fleet_seed                    : int   = 0     # reproducible spacing/speed draw

    # ── Simple local vehicle view ──────────────────────────────────────────────
    # The controller never receives the complete fleet. It receives the active
    # target plus at most one additional nearby vehicle. The front range grows
    # with the actual MPC horizon, while these fixed values ensure that the
    # maximum lane-change trigger and a recently passed car remain observable.
    local_min_front_range_m : float = 20.0
    local_rear_range_m      : float = 20.0
    local_range_margin_m    : float = 10.0

    # ── Episode budget ────────────────────────────────────────────────────────
    route_time_factor      : float = 1.8
    route_time_margin_s    : float = 20.0

    # ── Path planner / reference governor ─────────────────────────────────────
    # The planner's behaviour constants (trigger_dist, acc_safe_d, acc_gain,
    # lc_length, return_lc_length, pass_clear_dist, cruise_speed, a_lat_max,
    # a_long_max) are NOT defined here: they are AGENT-TUNABLE and live in
    # planner_params.json (defaults + hard bounds + safety invariants in
    # path_planner.py). The planner CODE remains fixed.

    # ── Immutable runtime safety envelope ─────────────────────────────────────
    # These values are deliberately outside planner_params.json and the
    # agent-tunable parameter files. Human preference may trade speed for
    # comfort, but it may not disable collision sensing or the emergency guard.
    safety_same_lane_half_width_m : float = 2.2
    safety_min_body_gap_m         : float = 1.0
    safety_emergency_ttc_s        : float = 1.25
    safety_caution_ttc_s          : float = 2.5
    safety_emergency_brake_mps2   : float = MIN_ACCELERATION
    safety_caution_brake_mps2     : float = -2.0
    safety_max_steer_rad           : float = 1.22
    safety_max_accel_mps2          : float = MAX_ACCELERATION
    safety_max_lateral_accel_mps2  : float = MAX_LATERAL_ACCELERATION
    safety_max_steer_rate_radps    : float = 2.0
    safety_max_jerk_mps3           : float = 8.0
    solver_deadline_ms              : float = 500.0

    # ── Stalled-overtake abort ────────────────────────────────────────────────
    # The planner's PASS state only exits once the ego is pass_clear_dist past
    # the target (or the target disappears). There is no exit for "cannot get
    # past", so a cruise_speed/a_long_max combination that leaves the ego
    # unable to build a speed differential parks it alongside the target in the
    # opposing lane indefinitely. That is what iteration 4 did: alongside from
    # t=11s, steering -37 deg at 3.1 m/s, then a 222 N*s impact with the Tesla
    # it was trying to pass. Ending the episode instead turns an unsafe crash
    # into a clean, diagnosable "not completed" rejection.
    overtake_stall_abort_s : float = 12.0   # [s] alongside without passing
    overtake_stall_gap_m   : float = 6.0    # [m] |longitudinal gap| counted
                                            # as "alongside"

    # Conservative footprint approximations used only by the independent
    # metric/safety layer. CARLA's collision sensor remains authoritative.
    ego_length_m  : float = 4.9
    ego_width_m   : float = 1.9
    npc_length_m  : float = 4.7
    npc_width_m   : float = 1.9

    # ── Episode video (top-down, rendered from recorded state — no live CARLA
    # camera capture; safe, zero crash risk, tiny files) ──────────────────────
    save_frames          : bool  = False   # True to record a low-res video per episode
    frame_interval_steps : int   = 20      # 1 sampled frame every 2s (at dt=0.1)
    video_format          : str   = 'mp4'   # 'mp4' | 'gif' | 'both'
    video_fps             : int   = 4       # playback fps
    video_width           : int   = 160     # [px] keep small — this is a debug clip
    video_height           : int   = 120    # [px]
    keep_frame_pngs       : bool  = False   # False = delete intermediate per-frame PNGs
                                            # once the video is encoded

    # ── CARLA server-side recorder (optional, NOT a video) ──────────────────────
    # client.start_recorder()/stop_recorder() — two lightweight RPC calls,
    # no sensor actor, no per-tick work. Saves a .log replay file per
    # episode (every actor's position/physics events). Replay it later
    # INSIDE CARLA (client.replay_file(...)) for full-fidelity visual
    # inspection, optionally attaching a camera AT REPLAY TIME to render an
    # actual video (see replay_to_video.py) — do that offline, separately
    # from training.
    record_carla_log      : bool  = False

    # ── Display ───────────────────────────────────────────────────────────────
    show_window    : bool = True
    follow_camera  : bool = True

    # ── Live plotting (see live_plot.py) ────────────────────────────────────────
    live_plot            : bool  = True   # True: open a real-time-updating
                                           # dashboard during the episode
                                           # (needs an interactive display;
                                           # off by default so an unattended
                                           # multi-iteration tuning run stays
                                           # fast/headless). Toggle with
                                           # `python train.py --live`.
    live_plot_every_steps : int   = 4       # redraw the live dashboard every
                                           # N sim steps
