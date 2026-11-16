"""
carla_interface.py — Overtake-the-fleet scenario, CARLA 0.9.16.
FIXED — the tuning agent must NOT modify this file (see program.md).

Scenario: ego starts LAST on a start->finish route (the real road network,
not a synthetic straight zone), behind n slower cars spaced out ahead of it.
Ego must catch and overtake each one in turn before the finish.

LOCAL STATE CONTRACT:
    x0 = [ego_6, active_target_4, nearest_additional_local_vehicle_4]
The complete fleet is never exposed to the controller. The active target stays
at indices 6:10, and indices 10:14 contain only the nearest additional vehicle
inside a range derived from the current MPC horizon. Full CARLA ground truth
is available separately to the evaluator for metrics and collision auditing.

PATH PLANNER: lives in path_planner.py (parameter-tunable by the agent via
planner_params.json; CODE fixed). This file owns only the CARLA side —
connection, spawning, state I/O, control application, NPC driving, and route
GEOMETRY generation — and delegates the per-step reference generation
(plan_reference) to its PathPlanner instance. The planner hands the
controller a reference window x_ref (N+1, 6) = [x_target, y_ref, psi_ref,
v_ref, road_lo, road_hi] that already contains the lane-change manoeuvre and
the hard road-edge bounds; mpc_controller.py's only job is to track it well.
See program.md for the full architecture and the fixed/tunable parameter
split.

Route generation uses ONLY the carla module — world.get_map().get_topology()
plus a Dijkstra search, densified with the wp.next(spacing) primitive. No
dependency on agents.navigation.global_route_planner: that helper ships as
loose .py files separate from the compiled carla bindings and wasn't
reliably importable across installs in practice.

To explore spawn points and pick a good start/end pair for config.py, run
once:
    python -c "
    from carla_interface import CarlaInterface
    from config import Config
    itf = CarlaInterface(Config())
    itf.print_spawn_points()
    "

CARLA steer convention (load-bearing, verified by experiment — do not
change without re-verifying in CARLA): VehicleControl.steer > 0 = RIGHT
turn = yaw INCREASES. This file's model convention is delta > 0 = LEFT =
yaw decreasing = steer < 0, so apply_control() NEGATES delta before sending
it to CARLA. The denominator is not the hard-coded 1.22 rad Lincoln
constant: it is read from the spawned actor's own physics control, and
further divided by CARLA's speed-dependent steering_curve gain, so a
commanded road-wheel angle is actually achieved. See
_read_vehicle_calibration() and apply_control().

Longitudinal: CARLA throttle/brake are normalised PEDAL positions, not
accelerations. apply_control() therefore inverts a simple resistance model
before touching a pedal, so the ax the MPC asks for is the ax the vehicle
gets (ax=0 now holds speed instead of coasting down). Set
cfg.long_accel_feedforward=False to recover the old raw ax/MAX_ACCEL map.
"""

import math
import os
import random
import sys
import time
from typing import List, Optional, Tuple

import numpy as np
from actor_ownership import owned_actors, ROLE_PREFIX
from vehicle_limits import WHEELBASE

# -- CARLA import --------------------------------------------------------------
_CARLA_ROOT = os.environ.get(
    'CARLA_ROOT',
    r'C:\Users\manas\switchdrive\CARLA_0.9.16\CARLA_0.9.16\PythonAPI')
import glob as _glob
for _egg in _glob.glob(os.path.join(_CARLA_ROOT, 'carla', 'dist', '*.egg')):
    if _egg not in sys.path:
        sys.path.insert(0, _egg)
if _CARLA_ROOT not in sys.path:
    sys.path.insert(0, _CARLA_ROOT)
try:
    import carla
except ImportError:
    _py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    raise ImportError(
        f"Install carla: pip install "
        f"{_CARLA_ROOT}\\carla\\dist\\carla-0.9.16-"
        f"{_py_tag}-{_py_tag}-win_amd64.whl")


MAX_STEER_RAD = 1.22   # fallback only — the real value is read from the actor
MAX_ACCEL     = 4.5    # [m/s²] tractive accel at full throttle. CALIBRATED from
                       # 3856 closed-loop samples (8 episodes, 0.2 s lag removed):
                       # through-origin fit 4.48. Was 3.0 -> the loop delivered
                       # 1.49x the requested acceleration.
MAX_DECEL     = 24.0   # [m/s²] effective decel per unit brake pedal, CALIBRATED
                       # from 1002 samples in the pedal range the controller
                       # actually uses (0.02-0.58): through-origin fit 24.1. This
                       # is a slope for the pedal map, NOT a claim that full brake
                       # gives 24 m/s^2 -- the map is linear and the real brake is
                       # not, so it is only trusted inside that range. Was 8.0 ->
                       # the loop delivered 3.01x the requested deceleration.
                       # Earlier history: was 5.0, which
                       # under-stated the MKZ's brakes: a requested -5 m/s²
                       # became brake=1.0 and produced ~-8 m/s² in practice.

# -- Longitudinal resistance model --------------------------------------------
# Deceleration acting on the vehicle with BOTH pedals released:
#     a_resist(v) = COAST_A0 + COAST_A2 * v²      [m/s², positive]
# Without this, throttle = ax/MAX_ACCEL means a commanded ax = 0 releases both
# pedals and the car actually decelerates at ~0.4 m/s². apply_control() adds
# a_resist back before choosing a pedal, which removes that standing bias and
# the dead band around ax = 0.
COAST_A0 = 0.35        # [m/s²] rolling resistance + driveline drag as v→0
COAST_A2 = 0.0028      # [m/s² / (m/s)²] aerodynamic drag

Waypoint = Tuple[float, float, float, float]

from path_planner import PathPlanner, load_params


def _npc_pedals(target_speed: float, err: float) -> Tuple[float, float]:
    """Throttle/brake for an NPC speed controller. NEVER both at once.

    A speed feed-forward plus a proportional correction on a SINGLE signed
    pedal axis: positive drives the throttle, negative the brake, so the two
    can never overlap and the equilibrium sits at err ≈ 0.
    """
    throttle_ff = float(np.clip(0.12 + 0.010*float(target_speed), 0.0, 0.6))
    demand      = throttle_ff + 0.20*float(err)
    if demand >= 0.0:
        return float(min(demand, 0.6)), 0.0
    return 0.0, float(min(-demand*0.8, 0.5))


class CarlaInterface:

    def __init__(self, cfg):
        self.cfg          = cfg
        self.vehicle      = None
        self._geometry: List[Waypoint] = []   # route geometry (x, y, yaw, _)
        self.waypoints: List[Waypoint] = []   # geometry + CURRENT speed profile
        self._ep_t = 0.0                      # episode clock
        self._last_vx = 0.0                   # cached longitudinal speed (get_state)
        # Steering calibration — overwritten from the actor in _spawn_ego().
        self.max_steer_rad  = MAX_STEER_RAD
        self.steering_curve = []              # [(speed_kmh, gain)] from CARLA
        self.last_reset_report = {}

        # Fleet (ego starts LAST, behind all n of them)
        self.slow_vehicles: List = []
        self._slow_wp_idx:  List[int]   = []   # per-car monotonic route index
        self._slow_target_v: List[float] = []  # per-car assigned cruise speed
        self._active_idx: Optional[int] = None  # which fleet member get_state() reports
        self._passed_indices = set()
        self._local_prediction_horizon_s = 1.0
        self.n_overtakes_completed = 0
        self.finish_reached = False
        self.race_finished  = False
        self.race_finish_t  = None
        self.collision_events = []
        self._collision_sensor = None
        self.collision_sensor_available = False

        self._connect()
        self._setup_world()
        self._spawn_ego()

        # -- Path planner (real-time lane-change reference governor) ---------
        # Logic is fixed (path_planner.py); its PARAMETERS are agent-tunable
        # via planner_params.json, re-applied at every episode start.
        self.planner = PathPlanner(cfg.lane_width, cfg.waypoint_spacing)
        self.planner.params = load_params()

    @property
    def _wp_idx(self) -> int:
        """Monotonic nearest-waypoint index (owned by the planner; exposed
        for simulator.py's off-path sanity check)."""
        return self.planner._wp_idx

    def _reset_planner_state(self):
        self.planner.reset_state()

    def apply_planner_params(self, params):
        """Adopt (possibly agent-tuned) planner params and rebuild the speed
        profile over the existing route geometry. Called by simulator.py at
        every episode start so tuned params take effect immediately."""
        self.planner.params = params
        if self._geometry:
            self.planner.set_route(self._geometry)
            self.waypoints = self.planner.waypoints

    # -- Connection ------------------------------------------------------------

    def _connect(self):
        print(f"\nConnecting to CARLA {self.cfg.carla_host}:{self.cfg.carla_port}")
        self.client = carla.Client(self.cfg.carla_host, self.cfg.carla_port)
        self.client.set_timeout(10.0)
        for attempt in range(20):
            try:
                ver = self.client.get_server_version()
                print(f"  Connected! Server: {ver}")
                self.client.set_timeout(self.cfg.carla_timeout)
                return
            except RuntimeError:
                print(f"  Waiting... {(attempt+1)*3}s / 60s")
                time.sleep(3)
        raise RuntimeError("Could not connect to CARLA. Is CarlaUE4.exe running?")

    def _setup_world(self):
        try:
            _w = self.client.get_world()
            _s = _w.get_settings()
            if _s.synchronous_mode:
                _s.synchronous_mode = False
                _s.fixed_delta_seconds = None
                _w.apply_settings(_s)
                time.sleep(0.3)
                print("  [Recovery] Reset CARLA from synchronous mode.")
        except Exception:
            pass

        current_map = self.client.get_world().get_map().name.split('/')[-1]
        if current_map != self.cfg.carla_map:
            print(f"  Loading {self.cfg.carla_map}...")
            self.world = self.client.load_world(self.cfg.carla_map)
            time.sleep(2.0)
        else:
            self.world = self.client.get_world()

        # Must run BEFORE sync mode and before _spawn_ego(): stale vehicles
        # occupy spawn points, and _spawn_ego() silently falls through to a
        # different point when one is taken.
        # get_actors() uses client snapshot state. On a fresh connection frame
        # zero can look empty even while old actors are present in the server.
        self.world.wait_for_tick(10.)
        self._purge_stale_actors()

        s = self.world.get_settings()
        s.synchronous_mode    = True
        s.fixed_delta_seconds = self.cfg.dt
        s.no_rendering_mode   = not self.cfg.show_window
        self.world.apply_settings(s)
        self.world.tick()
        print(f"  World ready | dt={self.cfg.dt}s")

    def _purge_stale_actors(self):
        """Remove this project's stale actors; reject unmodeled external traffic."""
        actors=list(self.world.get_actors())
        stale=owned_actors(actors)
        if getattr(self.cfg, 'purge_stale_actors', True) and stale:
            responses=self.client.apply_batch_sync(
                [carla.command.DestroyActor(a.id) for a in stale],True)
            errors=[r.error for r in responses if r.has_error()]
            if errors:raise RuntimeError(f'Stale-actor cleanup failed: {errors}')
            print(f'  Removed {len(stale)} owned stale actors')
        remaining=list(self.world.get_actors().filter('vehicle.*'))
        if remaining:
            raise RuntimeError('Baseline requires an empty traffic scene before spawning; '
                               f'unmanaged/stale vehicle IDs {[a.id for a in remaining]}. '
                               'Remove those actors explicitly or stop the other client.')

    def _spawn_ego(self):
        bp_lib = self.world.get_blueprint_library()
        bp = None
        for pat in [self.cfg.vehicle_blueprint,
                    'vehicle.lincoln.mkz_2020',
                    'vehicle.lincoln.mkz_2017',
                    'vehicle.lincoln*', 'vehicle.*']:
            c = bp_lib.filter(pat)
            if c:
                bp = c[0]; break
        if bp is None:
            raise RuntimeError("No ego blueprint found.")
        if bp.has_attribute('role_name'):
            bp.set_attribute('role_name', ROLE_PREFIX + 'vehicle')
        if bp.has_attribute('color'):
            bp.set_attribute('color', '0,100,255')

        if self.vehicle is not None:
            try: self.vehicle.destroy()
            except Exception: pass
            self.vehicle = None
            for _ in range(3): self.world.tick()

        pts = self.world.get_map().get_spawn_points()
        preferred = min(self.cfg.spawn_point_idx, len(pts) - 1)
        for idx in [preferred] + [i for i in range(len(pts)) if i != preferred]:
            try:
                self.vehicle = self.world.spawn_actor(bp, pts[idx])
                self.start_transform = pts[idx]
                self.world.tick()
                print(f"  Ego #{idx}: ({pts[idx].location.x:.1f},"
                      f"{pts[idx].location.y:.1f}) yaw={pts[idx].rotation.yaw:.1f}°")
                if idx != preferred:
                    # Loud, because it silently changes the whole scenario:
                    # the route geometry and the NPC placement are all built
                    # from wherever the ego lands.
                    print(f"  WARNING: spawn point {preferred} "
                          f"(cfg.spawn_point_idx) was occupied — fell back to "
                          f"{idx}. Usually means another CARLA client holds it; "
                          f"stale actors from a previous run are purged at "
                          f"startup, so this points at a live external client.")
                self._read_vehicle_calibration(bp)
                return
            except RuntimeError:
                continue
        raise RuntimeError("All spawn points occupied.")

    def _read_vehicle_calibration(self, bp):
        """Read the steering/geometry calibration from the ACTUAL spawned
        actor rather than trusting the module constants.

        Two things were previously hard-coded and never checked:
          * MAX_STEER_RAD = 1.22 rad (=70°) is only correct while the ego is
            a Lincoln MKZ. _spawn_ego() falls back through 'vehicle.*', so a
            busy map could hand us a bike or a truck and both the steering
            gain AND the wheelbase would be silently wrong.
          * CARLA scales the commanded steer by a speed-dependent
            `steering_curve` (x = km/h, y = fraction of max_steer_angle), so
            the road-wheel angle actually reached at cruise is well under
            `steer * max_steer_angle`. apply_control() now divides it out.
        """
        try:
            pc = self.vehicle.get_physics_control()
        except Exception as exc:
            print(f"  WARNING: physics control unreadable ({exc}); "
                  f"using MAX_STEER_RAD={MAX_STEER_RAD} rad, L={WHEELBASE} m")
            return

        steer_angles = [float(w.max_steer_angle) for w in pc.wheels
                        if float(w.max_steer_angle) > 0.0]
        if steer_angles:
            self.max_steer_rad = math.radians(max(steer_angles))
        try:
            self.steering_curve = [(float(p.x), float(p.y))
                                   for p in pc.steering_curve]
        except Exception:
            self.steering_curve = []

        # Wheelbase from the wheel positions (CARLA reports them in cm).
        # Reported, never silently substituted: the MPC's own WHEELBASE is a
        # separate constant and the two must be reconciled deliberately.
        wheelbase_measured = None
        try:
            if len(pc.wheels) == 4:
                # CARLA wheel order: front left/right, rear left/right.
                front = np.mean([(w.position.x, w.position.y)
                                 for w in pc.wheels[:2]], axis=0)
                rear = np.mean([(w.position.x, w.position.y)
                                for w in pc.wheels[2:]], axis=0)
                wheelbase_measured = float(np.linalg.norm(front-rear))/100.0
        except Exception:
            pass

        gain_cruise = self._steer_gain(self.cfg.reference_speed)
        print(f"  Ego calibration [{bp.id}]: "
              f"max_steer={math.degrees(self.max_steer_rad):.1f}° "
              f"(const was {math.degrees(MAX_STEER_RAD):.1f}°) | "
              f"steering_curve gain @{self.cfg.reference_speed:.0f}m/s = "
              f"{gain_cruise:.3f}")
        if wheelbase_measured and abs(wheelbase_measured - WHEELBASE) > 0.15:
            print(f"  WARNING: measured wheelbase {wheelbase_measured:.2f}m != "
                  f"model WHEELBASE {WHEELBASE}m — the kinematic model in "
                  f"mpc_controller.py is calibrated for a different vehicle.")

    def _steer_gain(self, v_mps: float) -> float:
        """CARLA's steering_curve gain at this speed (1.0 = full authority).

        The curve's x axis is km/h and its y axis is the fraction of
        max_steer_angle that a steer command of 1.0 actually reaches.
        """
        if not self.steering_curve:
            return 1.0
        kmh = abs(float(v_mps))*3.6
        xs = [p[0] for p in self.steering_curve]
        ys = [p[1] for p in self.steering_curve]
        order = np.argsort(xs)
        gain = float(np.interp(kmh, np.asarray(xs)[order], np.asarray(ys)[order]))
        return float(np.clip(gain, 0.1, 1.0))

    # -- Authoritative collision sensing ---------------------------------------

    def _destroy_collision_sensor(self):
        sensor = getattr(self, '_collision_sensor', None)
        if sensor is not None:
            try:
                sensor.stop()
                sensor.destroy()
            except Exception:
                pass
        self._collision_sensor = None
        self.collision_sensor_available = False

    def _attach_collision_sensor(self):
        self._destroy_collision_sensor()
        if getattr(self, 'vehicle', None) is None:
            return
        try:
            bp = self.world.get_blueprint_library().find('sensor.other.collision')
            sensor = self.world.spawn_actor(
                bp, carla.Transform(), attach_to=self.vehicle)

            def on_collision(event):
                other = getattr(event, 'other_actor', None)
                impulse = getattr(event, 'normal_impulse', None)
                magnitude = 0.0
                if impulse is not None:
                    magnitude = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
                self.collision_events.append({
                    'frame': int(getattr(event, 'frame', -1)),
                    'other_actor_id': int(getattr(other, 'id', -1)),
                    'other_type': str(getattr(other, 'type_id', 'unknown')),
                    'impulse': float(magnitude),
                })

            sensor.listen(on_collision)
            self._collision_sensor = sensor
            self.collision_sensor_available = True
        except Exception as exc:
            print(f'  WARNING: collision sensor unavailable: {exc}')

    @property
    def collision_occurred(self) -> bool:
        return bool(self.collision_events)

    # -- Fleet (slow vehicles) --------------------------------------------------

    def print_spawn_points(self):
        """Utility: list every spawn point's index/location so you can pick
        a good race_start_spawn_idx / race_end_spawn_idx pair."""
        pts = self.world.get_map().get_spawn_points()
        for i, p in enumerate(pts):
            print(f"  [{i:3d}] ({p.location.x:8.1f}, {p.location.y:8.1f})  "
                  f"yaw={p.rotation.yaw:6.1f}")
        print(f"  {len(pts)} spawn points total.")

    def generate_waypoints(self) -> List[Waypoint]:
        """Build the full start->finish route (self-contained topology +
        Dijkstra router — see _race_route), then hand it to the planner for
        the speed profile."""
        geo = self._race_route()
        self._geometry = geo
        self.planner.set_route(geo)
        self.waypoints = self.planner.waypoints
        # Cache the real cumulative arc-length once here — waypoint spacing
        # is NOT uniform on a real-road route (junctions, turns), so a
        # constant-spacing estimate is wrong; see get_state()'s finish check.
        self._race_arc = self._arc_lengths()
        self._align_to_first_waypoint()
        print(f"  Route: {len(self.waypoints)} waypoints "
              f"({self._race_arc[-1]:.0f}m)")
        return self.waypoints

    def _race_route(self, target_speed: float = 15.0) -> List[Waypoint]:
        """Builds the start->finish route using ONLY the carla module.

        world.get_map().get_topology() returns the road network as a list
        of (waypoint, waypoint) edges — one per atomic lane segment. This
        builds a graph from that, runs Dijkstra from the nearest topology
        node to the start spawn point to the nearest one to the end spawn
        point, then densifies the chosen edge sequence with
        wp.next(spacing)."""
        import heapq

        pts = self.world.get_map().get_spawn_points()
        i0  = min(self.cfg.race_start_spawn_idx, len(pts) - 1)
        i1  = min(self.cfg.race_end_spawn_idx,   len(pts) - 1)
        if i0 == i1:
            raise ValueError("race_start_spawn_idx and race_end_spawn_idx "
                             "must differ — pick two spawn points that are "
                             "far apart (see print_spawn_points()).")
        start_loc = pts[i0].location
        end_loc   = pts[i1].location

        topology = self.world.get_map().get_topology()
        if not topology:
            raise RuntimeError("world.get_map().get_topology() returned no "
                               "edges — is a map actually loaded?")

        def key(wp):
            # XY alone merges distinct lanes/roads at junctions and
            # stacked/parallel roads that happen to share coordinates —
            # keying on the waypoint's own road identity avoids corrupting
            # the routing graph with those false merges.
            loc = wp.transform.location
            return (int(wp.road_id), int(wp.section_id), int(wp.lane_id),
                    round(float(wp.s), 1), round(loc.z, 1))

        adj = {}       # node key -> [(neighbor key, distance, wp_a, wp_b), ...]
        node_wp = {}   # node key -> a representative waypoint (nearest-node search)
        for wp_a, wp_b in topology:
            ka, kb = key(wp_a), key(wp_b)
            d = wp_a.transform.location.distance(wp_b.transform.location)
            adj.setdefault(ka, []).append((kb, d, wp_a, wp_b))
            node_wp.setdefault(ka, wp_a)
            node_wp.setdefault(kb, wp_b)

        def nearest_node(loc):
            best_k, best_d = None, float('inf')
            for k, wp in node_wp.items():
                d = wp.transform.location.distance(loc)
                if d < best_d:
                    best_d, best_k = d, k
            return best_k

        k_start = nearest_node(start_loc)
        k_end   = nearest_node(end_loc)

        # Dijkstra over the topology graph (edge weight = segment length)
        dist = {k_start: 0.0}
        prev = {}
        pq = [(0.0, k_start)]
        visited = set()
        while pq:
            d_u, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == k_end:
                break
            for v, w, wp_a, wp_b in adj.get(u, []):
                nd = d_u + w
                if nd < dist.get(v, float('inf')):
                    dist[v] = nd
                    prev[v] = (u, wp_a, wp_b)
                    heapq.heappush(pq, (nd, v))

        if k_end != k_start and k_end not in prev:
            raise RuntimeError(
                f"No route found between spawn points {i0} and {i1} — they "
                "may be on disconnected parts of the road network. Try a "
                "different pair (see print_spawn_points()).")

        # Reconstruct the chosen edge sequence start -> end
        edges = []
        cur = k_end
        while cur != k_start:
            p, wp_a, wp_b = prev[cur]
            edges.append((wp_a, wp_b))
            cur = p
        edges.reverse()

        # Densify each edge with wp.next(spacing) so the fine geometry comes
        # straight off the road surface.
        sp = self.cfg.route_sampling_m
        geo = []
        for wp_a, wp_b in edges:
            wp = wp_a
            seg_len = wp_a.transform.location.distance(wp_b.transform.location)
            # Chord length underestimates curved edges; walk to the endpoint.
            n_steps = max(20, int(3.*seg_len/sp)+20)
            for _ in range(n_steps):
                t = wp.transform
                geo.append((t.location.x, t.location.y,
                           math.radians(t.rotation.yaw), target_speed))
                if t.location.distance(wp_b.transform.location) <= sp:
                    break
                nxts = wp.next(sp)
                if not nxts:
                    break
                # Follow the branch belonging to this Dijkstra edge instead
                # of an arbitrary first branch — at a junction wp.next() can
                # return multiple candidates (different roads/lanes), and
                # always taking nxts[0] could walk the densified geometry
                # onto the wrong branch.
                wp = min(
                    nxts,
                    key=lambda candidate: (
                        0 if (candidate.road_id == wp_b.road_id and
                              candidate.lane_id == wp_b.lane_id) else 1,
                        candidate.transform.location.distance(
                            wp_b.transform.location)))
        if edges:
            t = edges[-1][1].transform
            geo.append((t.location.x, t.location.y,
                       math.radians(t.rotation.yaw), target_speed))

        if len(geo) < 10:
            raise RuntimeError(
                f"Route between spawn points {i0} and {i1} only produced "
                f"{len(geo)} waypoints — they may be too close together. "
                "Try a different pair (see print_spawn_points()).")
        return geo

    def _align_to_first_waypoint(self):
        if not self.waypoints:
            return
        x0, y0, yaw0, _ = self.waypoints[0]
        loc = carla.Location(x=float(x0), y=float(y0), z=0.5)
        rot = carla.Rotation(yaw=float(math.degrees(yaw0)))
        self.start_transform = carla.Transform(loc, rot)
        self.vehicle.set_transform(self.start_transform)
        for _ in range(5):
            self.world.tick()
        print(f"  Aligned to WP[0]: ({x0:.2f},{y0:.2f}) yaw={math.degrees(yaw0):.1f}°")

    def spawn_slow_vehicle(self):
        """Spawns the whole n-car fleet, ego starting LAST behind all of
        them. Kept under this name (not spawn_fleet) so tick()/reset() call
        it uniformly."""
        if not self.waypoints:
            raise RuntimeError("Generate waypoints first.")
        self.destroy_slow()

        bp_lib = self.world.get_blueprint_library()
        bps = bp_lib.filter(self.cfg.slow_vehicle_blueprint) or bp_lib.filter('vehicle.tesla*')
        bp0 = bps[0]
        if bp0.has_attribute('role_name'):bp0.set_attribute('role_name',ROLE_PREFIX+'npc')

        arc = self._arc_lengths()
        rng = random.Random(self.cfg.fleet_seed)

        # Gaps are measured from the ego's LIVE arc position. reset() spins
        # the ego up before calling this, so anchoring the fleet at the route
        # origin made the real first gap shorter than cfg.first_gap_m by
        # however far the ego had already rolled. See reset().
        ego_s = self._ego_arc_s()
        s = ego_s + self.cfg.first_gap_m
        # A car needs route AHEAD of it to steer toward: _control_slow() looks
        # 5 waypoints (~10 m) forward. Spawned any closer to the end, it runs
        # out of lookahead almost immediately and stalls there. Reject those
        # placements explicitly instead of relying on _waypoint_at_arc()'s
        # bare s > arc[-1] test.
        tail_margin = max(6.0*self.cfg.route_sampling_m, 15.0)
        usable_end = arc[-1] - tail_margin
        n_spawned = 0
        for i in range(self.cfg.n_slow_vehicles):
            wp = self._waypoint_at_arc(s, arc) if s <= usable_end else None
            if wp is None:
                print(f"  WARNING: fleet car {i} — no route left at "
                     f"s={s:.0f}m (usable end {usable_end:.0f}m of "
                     f"{arc[-1]:.0f}m); spawning only {n_spawned} of "
                     f"{self.cfg.n_slow_vehicles}. Shorten first_gap_m/"
                     f"slow_spacing_m or pick a longer start/end spawn pair.")
                break
            x, y, yaw, _ = wp
            bp = bp0
            if bp.has_attribute('color'):
                bp.set_attribute('color', f'{(20+i*30) % 255},200,{(40+i*25) % 255}')
            tf = carla.Transform(carla.Location(x=x, y=y, z=0.5),
                                carla.Rotation(yaw=math.degrees(yaw)))
            actor = self.world.try_spawn_actor(bp, tf)
            # Retry nearby road samples instead of silently reducing fleet size.
            for retry in range(1, 11):
                if actor is not None:break
                candidate_s = s + 2.*retry
                if candidate_s > usable_end:break
                candidate = self._waypoint_at_arc(candidate_s, arc)
                x, y, yaw, _ = candidate
                tf = carla.Transform(carla.Location(x=x, y=y, z=.5),
                                     carla.Rotation(yaw=math.degrees(yaw)))
                actor = self.world.try_spawn_actor(bp, tf)
                if actor is not None:s = candidate_s
            if actor is None:
                self.destroy_slow()
                raise RuntimeError(f'Cannot spawn requested fleet car {i}; baseline is invalid')

            v_target = rng.uniform(self.cfg.slow_speed_min, self.cfg.slow_speed_max)
            actor.set_target_velocity(carla.Vector3D(
                x=v_target*math.cos(yaw), y=v_target*math.sin(yaw), z=0.0))

            self.slow_vehicles.append(actor)
            self._slow_wp_idx.append(self._nearest_wp_idx(x, y))
            self._slow_target_v.append(v_target)
            n_spawned += 1

            gap = rng.uniform(-self.cfg.slow_spacing_jitter_m,
                              self.cfg.slow_spacing_jitter_m)
            s += max(15.0, self.cfg.slow_spacing_m + gap)

        if n_spawned != self.cfg.n_slow_vehicles:
            self.destroy_slow()
            raise RuntimeError('Insufficient route for requested fleet; baseline is invalid')
        for _ in range(3):
            self.world.tick()
        print(f"  Fleet: {n_spawned} car(s) spawned, speeds "
             f"{[f'{v:.1f}' for v in self._slow_target_v]} m/s, "
             f"ego starts last behind all of them.")

        self._active_idx = None
        self._passed_indices = set()
        self.n_overtakes_completed = 0
        self.finish_reached = False
        self.race_finished = False
        self.race_finish_t = None

    def destroy_slow(self):
        """Destroy every simulated NPC during episode reset/cleanup."""
        had_actors = bool(self.slow_vehicles)
        for actor in self.slow_vehicles:
            try:
                actor.destroy()
            except Exception:
                pass
        self.slow_vehicles   = []
        self._slow_wp_idx    = []
        self._slow_target_v  = []
        self._passed_indices = set()
        if had_actors:
            for _ in range(3):
                self.world.tick()

    def _control_slow(self):
        """Pure-pursuit + speed-P-controller pattern, applied per fleet
        member, each against its own position in the shared route."""
        wps = self.waypoints
        if not wps:
            return
        for i, actor in enumerate(self.slow_vehicles):
            try:
                T   = actor.get_transform()
                V   = actor.get_velocity()
                yaw = math.radians(T.rotation.yaw)
                vx  = V.x*math.cos(yaw) + V.y*math.sin(yaw)
                px, py = T.location.x, T.location.y

                idx = self._slow_wp_idx[i]
                end = min(len(wps), idx + 30)
                best_d = math.hypot(wps[idx][0]-px, wps[idx][1]-py)
                for j in range(idx, end):
                    d = math.hypot(wps[j][0]-px, wps[j][1]-py)
                    if d < best_d:
                        best_d = d; idx = j
                self._slow_wp_idx[i] = idx

                ahead = min(idx + 5, len(wps) - 1)
                tx, ty = wps[ahead][0], wps[ahead][1]

                # END OF ROUTE. `ahead` saturates at the last waypoint, so a
                # car that drives past it starts steering toward a point
                # BEHIND itself, saturates the steer command, turns across
                # the road and parks there blocking a lane. Coast to a stop
                # in-lane instead.
                if (idx >= len(wps)-2 and
                        (tx-px)*math.cos(yaw) + (ty-py)*math.sin(yaw) <= 0.5):
                    actor.apply_control(carla.VehicleControl(
                        throttle=0.0, brake=0.4, steer=0.0))
                    continue

                sv  = self._slow_target_v[i]
                # Curvature-aware cap: wps[idx][3] is the SAME curvature-
                # profiled speed (path_planner.curvature_speed_profile, under
                # self.planner.params.a_lat_max/a_long_max) the ego's own
                # reference is capped by. NPC nominal cruise is only reduced
                # when even the ego's higher ceiling gets capped below it —
                # i.e. only at corners tight enough to matter. Without this
                # the fleet had NO curvature term at all: a car the ego had
                # already passed and left behind would hold its full nominal
                # speed through a corner the ego was correctly slowing for,
                # close the gap, and rear-end it.
                sv = min(sv, float(wps[idx][3]))
                err = sv - vx
                # Mutually exclusive pedals — see _npc_pedals() above for why
                # the old law pressed both.
                thr, brk = _npc_pedals(sv, err)

                target_yaw = math.atan2(ty - py, tx - px)
                angle_err  = math.atan2(math.sin(target_yaw - yaw),
                                        math.cos(target_yaw - yaw))
                steer = float(np.clip(0.6 * angle_err, -0.2, 0.2))

                actor.apply_control(carla.VehicleControl(
                    throttle=thr, brake=brk, steer=steer))
            except Exception:
                pass

    # -- Active-target selection ------------------------------------------------
    #
    # Runs once per step, BEFORE plan_reference() (called from get_state()).
    # Keeps the SAME target locked while the planner is mid-manoeuvre
    # (LC_LEFT/PASS/LC_RIGHT) so it can't switch targets partway through an
    # overtake; otherwise picks whichever car is nearest ahead of the ego.

    def set_local_prediction_horizon(self, horizon_s: float):
        """Set the controller's local look-ahead from its actual ``N*dt``."""
        self._local_prediction_horizon_s = max(float(horizon_s), 0.1)

    def _route_position(self, x: float, y: float, hint: int):
        arc = getattr(self, '_race_arc', None)
        if arc is None or not len(arc):
            arc = self._arc_lengths()
            self._race_arc = arc
        lo = max(0, int(hint)-20)
        hi = min(len(self.waypoints), int(hint)+40)
        if hi <= lo:
            lo, hi = 0, len(self.waypoints)
        j = min(range(lo, hi), key=lambda q: math.hypot(
            self.waypoints[q][0]-x, self.waypoints[q][1]-y))
        return float(arc[j]), j

    def _route_gaps(self, ego_x: float, ego_y: float):
        ego_s, _ = self._route_position(
            ego_x, ego_y, getattr(self.planner, '_wp_idx', 0))
        gaps = {}
        for i, actor in enumerate(self.slow_vehicles):
            transform = actor.get_transform()
            hint = self._slow_wp_idx[i] if i < len(self._slow_wp_idx) else 0
            slow_s, j = self._route_position(
                transform.location.x, transform.location.y, hint)
            if i < len(self._slow_wp_idx):
                self._slow_wp_idx[i] = max(self._slow_wp_idx[i], j)
            gaps[i] = slow_s-ego_s
        return gaps

    def _select_active_target(self, ego_x: float, ego_y: float):
        state = self.planner._lc_state if hasattr(self, 'planner') else 'FOLLOW'
        mid_manoeuvre = state in ('LC_LEFT', 'PASS', 'LC_RIGHT')
        gaps = self._route_gaps(ego_x, ego_y)
        clear_dist = getattr(self.planner.params, 'pass_clear_dist', 8.0)

        # Count every physical pass once, independently of which car happened
        # to be the planner's active target. This remains correct when a close
        # sequence of cars is passed without returning between each pair.
        for i, gap in gaps.items():
            if gap < -clear_dist:
                self._passed_indices.add(i)
        self.n_overtakes_completed = len(self._passed_indices)

        if mid_manoeuvre and self._active_idx is not None:
            # Locked: keep the current target while the local additional slot
            # tracks whichever vehicle is next.
            return

        # Not mid-manoeuvre: release the lock if the previous target is now
        # clearly behind (successfully passed, or otherwise left behind).
        if self._active_idx is not None:
            g = gaps.get(self._active_idx, -math.inf)
            if g < -clear_dist:
                self._active_idx = None

        if self._active_idx is None:
            # Search for the nearest car still ahead.
            best_i, best_g = None, float('inf')
            for i in range(len(self.slow_vehicles)):
                g = gaps.get(i, math.inf)
                if i not in self._passed_indices and 0 < g < best_g:
                    best_i, best_g = i, g
            self._active_idx = best_i

    def _actor_state(self, index: int) -> np.ndarray:
        try:
            actor = self.slow_vehicles[index]
            transform = actor.get_transform()
            velocity = actor.get_velocity()
            yaw = math.radians(transform.rotation.yaw)
            speed = velocity.x*math.cos(yaw) + velocity.y*math.sin(yaw)
            return np.array([transform.location.x, transform.location.y,
                             yaw, abs(speed)], dtype=float)
        except Exception:
            return np.full(4, np.nan)

    # -- State -------------------------------------------------------------------

    def get_state(self) -> np.ndarray:
        """Return ego, active target, and one additional local vehicle.

        The output always has 14 states. Actors outside the simple local range
        are represented by NaNs and are invisible to the planner/controller.
        """
        T   = self.vehicle.get_transform()
        V   = self.vehicle.get_velocity()
        AV  = self.vehicle.get_angular_velocity()
        yaw = math.radians(T.rotation.yaw)
        vx  =  V.x*math.cos(yaw) + V.y*math.sin(yaw)
        vy  = -V.x*math.sin(yaw) + V.y*math.cos(yaw)
        r   = math.radians(AV.z)
        self._last_vx = float(vx)  # consumed by apply_control()
        ego = np.array([T.location.x, T.location.y, yaw, vx, vy, r])

        self._select_active_target(T.location.x, T.location.y)

        gaps = self._route_gaps(T.location.x, T.location.y)
        ego_speed = max(abs(float(vx)), 1.0)
        return_length = self.planner._required_ramp_length(
            self.planner.params.return_lc_length,
            abs(self.planner._lat_offset or self.cfg.lane_width), ego_speed)
        return_time = return_length/ego_speed + 0.5
        worst_return_gap = (
            float(self.planner.params.return_front_gap)
            + max(ego_speed-float(self.cfg.slow_speed_min), 0.0)*return_time
            + 5.0)
        front_range = max(
            float(self.cfg.local_min_front_range_m),
            ego_speed*self._local_prediction_horizon_s
            + float(self.cfg.local_range_margin_m),
            self.planner.effective_trigger_distance(ego_speed, self.cfg.slow_speed_min)+5.0,
            worst_return_gap)
        rear_range = max(float(self.cfg.local_rear_range_m),
                         float(self.planner.params.pass_clear_dist)+5.0)

        def is_local(index):
            gap = gaps.get(index, math.inf)
            return -rear_range <= gap <= front_range

        active = (self._actor_state(self._active_idx)
                  if self._active_idx is not None and is_local(self._active_idx)
                  else np.full(4, np.nan))
        local_others = [i for i in range(len(self.slow_vehicles))
                        if i != self._active_idx and is_local(i)]
        ahead = [i for i in local_others if gaps[i] > 0.0]
        if ahead:
            additional_idx = min(ahead, key=lambda i: gaps[i])
        elif local_others:
            additional_idx = min(local_others, key=lambda i: abs(gaps[i]))
        else:
            additional_idx = None
        additional = (self._actor_state(additional_idx)
                      if additional_idx is not None
                      else np.full(4, np.nan))

        # Finish detection: ego's own arc-length position (owned by the
        # planner's monotonic waypoint search) close to the route's end.
        # Uses the real cumulative arc-length, not an index-count times a
        # constant spacing — waypoint spacing is not uniform on a real-road
        # route (junctions, turns), so that estimate was wrong there.
        if not self.finish_reached and self.waypoints:
            arc = getattr(self, '_race_arc', None)
            if arc is None or len(arc) != len(self.waypoints):
                arc = self._arc_lengths()
                self._race_arc = arc
            idx = min(self.planner._wp_idx, len(arc) - 1)
            remaining = float(arc[-1] - arc[idx])
            if remaining <= self.cfg.finish_radius_m:
                self.finish_reached = True
                if self.n_overtakes_completed >= len(self.slow_vehicles):
                    self.race_finished = True
                    self.race_finish_t = self._ep_t

        return np.concatenate([ego, active, additional])

    def get_fleet_state(self) -> np.ndarray:
        """Ground-truth fleet snapshot for evaluation only, never control."""
        if not self.slow_vehicles:
            return np.empty(0, dtype=float)
        return np.concatenate([
            self._actor_state(i) for i in range(len(self.slow_vehicles))])

    # -- Arc-length helpers (route geometry, computed once) ----------------------

    def _arc_lengths(self) -> np.ndarray:
        wps = self.waypoints
        arc = np.zeros(len(wps))
        for i in range(1, len(wps)):
            arc[i] = arc[i-1] + math.hypot(wps[i][0]-wps[i-1][0],
                                           wps[i][1]-wps[i-1][1])
        return arc

    def _ego_arc_s(self) -> float:
        """Arc-length position of the ego along the route [m]."""
        T = self.vehicle.get_transform()
        px, py = T.location.x, T.location.y
        wps = self.waypoints
        arc = self._arc_lengths()
        j = min(range(len(wps)),
                key=lambda i: math.hypot(wps[i][0]-px, wps[i][1]-py))
        # Project the residual onto the local heading so the result is
        # continuous between waypoints rather than quantised to the spacing.
        yaw = wps[j][2]
        residual = (px-wps[j][0])*math.cos(yaw) + (py-wps[j][1])*math.sin(yaw)
        return float(arc[j] + residual)

    def _waypoint_at_arc(self, s: float, arc: np.ndarray) -> Optional[Waypoint]:
        if s > arc[-1]:
            return None
        j = int(np.searchsorted(arc, s))
        j = min(j, len(self.waypoints) - 1)
        return self.waypoints[j]

    def _nearest_wp_idx(self, x: float, y: float) -> int:
        wps = self.waypoints
        best_i, best_d = 0, float('inf')
        for i, w in enumerate(wps):
            d = math.hypot(w[0]-x, w[1]-y)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    # -- Path planner (delegated to path_planner.PathPlanner) ------------------

    def plan_reference(self, x0: np.ndarray, N: int, dt: float) -> np.ndarray:
        """Per-step reference generation — delegated to the PathPlanner
        (fixed logic, agent-tunable parameters; see path_planner.py and
        program.md). Returns x_ref (N+1, 6)."""
        return self.planner.plan_reference(x0, N, dt)

    def print_waypoint_info(self):
        wps = self.waypoints
        if not wps:
            return
        yaws = [math.degrees(w[2]) for w in wps]
        print(f"\n  -- Waypoints -------------------------------------")
        print(f"  Count     : {len(wps)} × {self.cfg.waypoint_spacing}m = "
              f"{len(wps)*self.cfg.waypoint_spacing:.0f}m")
        print(f"  WP[0]     : x={wps[0][0]:.2f}  y={wps[0][1]:.2f}  "
              f"yaw={math.degrees(wps[0][2]):.1f}°")
        print(f"  Heading range: {min(yaws):.1f}° – {max(yaws):.1f}°  "
              f"({'straight' if max(yaws)-min(yaws) < 5 else 'CURVED!'})")
        print(f"  lane_width={self.cfg.lane_width}m")
        print(f"  -------------------------------------------------\n")

    # -- Control -----------------------------------------------------------------

    def _resistive_accel(self, v: float) -> float:
        """Deceleration [m/s², positive] with both pedals released."""
        return COAST_A0 + COAST_A2*float(v)*float(v)

    def apply_control(self, delta_rad: float, ax: float):
        """Map a model command (delta_rad [rad], ax [m/s²]) onto CARLA pedals.

        STEER — delta_rad>0 = LEFT (model) → steer<0 → CARLA LEFT (negated,
        see the module docstring for the verified sign chain). What varies
        with the vehicle is the GAIN: `steer` is a fraction of the wheel's
        own max_steer_angle, and CARLA further scales it by the speed-
        dependent steering_curve, so the old fixed `/1.22` under-delivered
        the requested road-wheel angle by roughly the curve's gain
        (typically 10-20% at cruise). Both are divided out here, so a
        requested delta_rad is actually reached.

        ACCEL — CARLA throttle/brake are normalised PEDAL positions, not
        accelerations. `throttle = ax/MAX_ACCEL` therefore does NOT deliver
        ax: most visibly, ax = 0 released both pedals and the car coasted
        down at ~0.4 m/s². The resistance model is inverted first, so the
        pedal is chosen to produce the requested NET acceleration and the
        mapping is continuous through ax = 0 (no dead band). Exact tracking
        still depends on the engine map, so simulator.py also reports
        `ax_tracking_rms_m_s2` (requested vs achieved) as a live check.
        """
        try:
            v = float(self._last_vx)
        except (TypeError, ValueError):
            v = 0.0

        gain  = self._steer_gain(v)
        steer = float(np.clip(-delta_rad / (self.max_steer_rad*gain), -1.0, 1.0))

        if getattr(self.cfg, 'long_accel_feedforward', True):
            a_net = float(ax) + self._resistive_accel(v)
        else:
            a_net = float(ax)   # legacy raw pedal map

        if a_net >= 0.0:
            throttle = float(np.clip(a_net / MAX_ACCEL, 0.0, 1.0))
            brake    = 0.0
        else:
            throttle = 0.0
            brake    = float(np.clip(-a_net / MAX_DECEL, 0.0, 1.0))
        self.vehicle.apply_control(carla.VehicleControl(
            steer=steer, throttle=throttle, brake=brake))

    # -- Tick ----------------------------------------------------------------

    def tick(self):
        self._ep_t += self.cfg.dt
        self._control_slow()
        self.world.tick()
        if self.cfg.follow_camera:
            self._update_spectator()

    # -- CARLA server-side recorder (NOT a video — a lightweight replay log) ----
    #
    # client.start_recorder()/stop_recorder(): two RPC calls, no sensor
    # actor, no per-tick work, no synchronous queue draining. This is the
    # low-risk alternative to a live camera sensor (which was tried and
    # crashed CARLA in practice). Saves every actor's position/physics
    # events per frame to a .log file. To get an actual VIDEO from it,
    # replay the log later (client.replay_file(path, ...)) with a camera
    # attached — do that OFFLINE, separately from training, so a replay/
    # render issue can never take down a live tuning run.

    def start_recording(self, log_path: str) -> bool:
        """Start the recorder for this episode. Returns False (and leaves
        recording off) if unavailable — callers should continue the
        episode either way; a failed recording must never abort a run."""
        try:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            self.client.start_recorder(os.path.abspath(log_path))
            return True
        except Exception as e:
            print(f"  CARLA recorder unavailable ({e}); continuing without a recording")
            return False

    def stop_recording(self):
        """Stop the recorder. Safe to call even if recording was never
        started, and safe to call more than once — always call this in a
        finally block so a recording never bleeds into the next episode."""
        try:
            self.client.stop_recorder()
        except Exception:
            pass

    def _update_spectator(self):
        try:
            t   = self.vehicle.get_transform()
            yaw = math.radians(t.rotation.yaw)
            self.world.get_spectator().set_transform(carla.Transform(
                carla.Location(
                    x=t.location.x - 20*math.cos(yaw),
                    y=t.location.y - 20*math.sin(yaw),
                    z=t.location.z + 20),
                carla.Rotation(pitch=-30, yaw=t.rotation.yaw)))
        except Exception:
            pass

    # -- Reset -----------------------------------------------------------------

    # Spin-up budget: how many ticks reset() may spend bringing the ego to
    # cfg.initial_speed, and how close is close enough.
    RESET_SPINUP_STEPS = 60      # 6.0s at dt=0.1 — a ceiling, not a cost
    RESET_SPEED_TOL    = 0.25    # [m/s]

    def _ego_speed(self) -> float:
        T = self.vehicle.get_transform()
        V = self.vehicle.get_velocity()
        yaw = math.radians(T.rotation.yaw)
        return V.x*math.cos(yaw) + V.y*math.sin(yaw)

    def _zero_ego_motion(self):
        """Kill BOTH linear and angular velocity.

        set_target_velocity() alone leaves the yaw rate from the end of the
        previous episode spinning, which then leaks into the first samples of
        the next one.
        """
        zero = carla.Vector3D(0.0, 0.0, 0.0)
        try:
            self.vehicle.set_target_velocity(zero)
            self.vehicle.set_target_angular_velocity(zero)
        except Exception:
            pass

    def reset(self, initial_speed: float = 0.0):
        """Put the ego at the configured start pose and speed, then place the
        fleet ahead of it, so step 0 of the episode IS the configured state.

        Sequence: stop -> teleport -> spin up under closed loop until the
        WHEELS and chassis actually carry initial_speed -> TELEPORT BACK to
        the start pose keeping that speed -> place the fleet -> report what
        was achieved.

        The teleport back matters. The spin-up necessarily rolls the ego some
        20 m down the route, and fleet gaps are measured from the ego's live
        position, so leaving it there slides the whole fleet downstream — the
        fleet already spans most of the route, so that shift pushed the LAST
        car onto the final waypoints, where it has no lookahead left to steer
        toward — it then turned across the road and parked there blocking a
        lane. Returning to the start pose first keeps the route budget
        exactly as it was while still starting the episode at the configured
        speed.
        """
        self._destroy_collision_sensor()
        self.collision_events = []
        self.stop_recording()   # any leftover recorder session from a
                                # previous episode must not bleed into this one
        self._ep_t = 0.0
        self._reset_planner_state()

        # 1. Stop, and clear every carry-over from the previous episode.
        self.vehicle.apply_control(carla.VehicleControl(brake=1.0, steer=0.0))
        for _ in range(3):
            self._zero_ego_motion()
            self.world.tick()
        self.destroy_slow()

        # 2. Teleport to the start pose and let the suspension settle while
        #    the brake is still held, so nothing creeps off the mark.
        self.vehicle.set_transform(self.start_transform)
        for _ in range(5):
            self._zero_ego_motion()
            self.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            self.world.tick()

        # 3. Spin up to initial_speed through the normal pedal path, so the
        #    wheel speeds are consistent with the body speed and there is no
        #    slip transient bleeding into the first control steps.
        self._last_vx = 0.0
        spinup_steps = 0
        if initial_speed > 0.05:
            for _ in range(self.RESET_SPINUP_STEPS):
                v = self._ego_speed()
                self._last_vx = v
                if abs(v - initial_speed) <= self.RESET_SPEED_TOL:
                    break
                self.apply_control(
                    0.0, float(np.clip(2.0*(initial_speed-v), -MAX_DECEL, MAX_ACCEL)))
                self.world.tick()
                spinup_steps += 1
        self.vehicle.apply_control(carla.VehicleControl())

        # 4. Back to the start pose, carrying the speed we just built. This is
        #    a pure translation, so the wheels keep their angular velocity and
        #    there is no slip transient to re-acquire.
        v_spun = self._ego_speed()
        self.vehicle.set_transform(self.start_transform)
        yaw = math.radians(self.start_transform.rotation.yaw)
        self.vehicle.set_target_velocity(carla.Vector3D(
            x=v_spun*math.cos(yaw), y=v_spun*math.sin(yaw), z=0.0))
        self.world.tick()

        # 5. Place the fleet relative to the ego, which is now back on its mark.
        self.spawn_slow_vehicle()

        v_final = self._ego_speed()
        self._last_vx = v_final
        self.last_reset_report = {
            'initial_speed_requested': float(initial_speed),
            'initial_speed_achieved':  float(v_final),
            'spinup_steps':            int(spinup_steps),
        }
        try:
            start_drift = abs(self._ego_arc_s())
            self.last_reset_report['start_drift_m'] = float(start_drift)
        except Exception:
            start_drift = float('nan')

        self._attach_collision_sensor()
        gaps = self._route_gaps(self.vehicle.get_location().x, self.vehicle.get_location().y)
        self.last_reset_report['initial_gap_requested'] = float(self.cfg.first_gap_m)
        self.last_reset_report['initial_gap_achieved'] = min(
            (g for g in gaps.values() if g > 0.), default=float('nan'))
        self.last_reset_report['fleet_count_requested'] = int(self.cfg.n_slow_vehicles)
        self.last_reset_report['fleet_count_achieved'] = len(self.slow_vehicles)
        self.last_reset_report['speed_within_tolerance'] = (
            abs(self._ego_speed()-initial_speed) <= self.RESET_SPEED_TOL)

        print(f"  Reset: v0={v_final:.2f}/{initial_speed:.2f} m/s "
              f"({spinup_steps} spin-up ticks) | "
              f"gap={self.last_reset_report['initial_gap_achieved']:.1f}/"
              f"{self.cfg.first_gap_m:.1f} m | "
              f"start drift={start_drift:.2f} m")

        if self.cfg.follow_camera:
            self._update_spectator()

    # -- Cleanup ---------------------------------------------------------------

    def cleanup(self):
        """Tear down in independent steps.

        Each step fails on its own: a failure destroying the ego must not
        skip the async-mode restore and leave the server stuck in
        synchronous mode, where the next run stalls waiting for ticks
        nobody sends.
        """
        self._destroy_collision_sensor()
        for label, action in (
            ('stop recorder',  self.stop_recording),
            ('destroy NPCs',   self.destroy_slow),
            ('destroy ego',    lambda: self.vehicle and self.vehicle.destroy()),
        ):
            try:
                action()
            except Exception as e:
                print(f"Cleanup ({label}): {e}")
        self.vehicle = None
        try:
            remaining=owned_actors(self.world.get_actors())
            if remaining:
                self.client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in remaining],True)
        except Exception as exc:
            print(f'Cleanup verification: {exc}')
        try:
            s = self.world.get_settings()
            s.synchronous_mode    = False
            s.fixed_delta_seconds = None
            self.world.apply_settings(s)
            print("CARLA restored to async mode.")
        except Exception as e:
            print(f"Cleanup (restore async mode): {e}")
