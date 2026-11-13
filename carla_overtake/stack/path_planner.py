"""
path_planner.py — real-time lane-change reference governor.

The CODE in this file is FIXED — the agent must NEVER rewrite it. What the
agent MAY do is tune the PARAMETERS in `PlannerParams`, by returning a
"planner_params" object in its JSON response (see program.md).
train.py validates every proposed value (via validate_update() below) against
PARAM_BOUNDS and the safety invariants below, writes the result to
planner_params.json, and the next episode picks it up. The state machine,
safety checks, and geometry logic are not tunable. Bounded parameters still
require episode validation.

This module deliberately does NOT import carla — it is pure geometry/logic,
testable offline. carla_interface.py owns the CARLA side and delegates the
per-step reference generation here.

Interface consumed by carla_interface.py / simulator.py:
    p = PathPlanner(lane_width, waypoint_spacing)
    p.params = load_params()                # per-episode
    p.set_route(geometry)                   # (x, y, yaw[, v]) list; applies
                                            # the curvature speed profile
    p.reset_state()                         # per-episode
    x_ref = p.plan_reference(x0, N, dt)     # per control step, (N+1, 6)
"""

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from typing import List, Tuple

import numpy as np
from vehicle_limits import (MAX_PREDICTED_SPEED, MAX_ACCELERATION, MIN_ACCELERATION,
                            MAX_LATERAL_ACCELERATION, acceleration_limit)

# Final-code layout: the parameter files live in <repo>/params/ (tracked by
# git, one version per branch), not in the working directory.
PARAMS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'params', 'planner_params.json')

# Longest synthetic straight overtake zone the base scenario's map geometry
# supports. carla_interface._straight_waypoints() lays a geometric straight
# line over this distance before handing off to the real road; past the first
# bend that line leaves the pavement (verified at config.spawn_point_idx=10 on
# Town01, where the road bends at ~118 m). The worst-case manoeuvre budget
# below is checked against it by check_geometry_budget().
MAX_STRAIGHT_ZONE_M = 118.0

# Divide-by-zero guard for the v = sqrt(a_lat_max/kappa) corner cap below.
#
# This value does NOT shape the speed profile, and must not be raised in the
# hope that it will: the cap only binds where sqrt(a_lat_max/kappa) drops
# below max_speed, i.e. above kappa = a_lat_max/max_speed^2, which is
# 0.0039-0.0156 across the allowed parameter ranges — 39-156x this floor.
# Any kappa under that yields min(max_speed, something larger) = max_speed
# whatever the floor is, so profiles are bit-identical at 1e-9 and 1e-4, and
# the widest band this can hide is 0.0625 m/s^2 of lateral demand against an
# a_lat_max of at least 2.43. Verified by check_curvature_floor_is_inert().
#
# The lever for how hard the ego slows for corners is a_lat_max (agent-
# tunable), not this constant. Raising this toward real corner curvature
# (0.04 ~= a 25 m radius, a routine city bend) would exempt corners that
# genuinely require braking — which is exactly what an earlier revision did.
CURVATURE_NOISE_FLOOR = 1e-4

# Slowest speed the ego may be forced to enter a lane-change ramp at.
# a_lat_max now governs the ramp, so too low a value makes the pre-ramp speed
# cap hold the ego BELOW the vehicle it is trying to pass — it then never
# closes to trigger_dist and sits in FOLLOW for the entire episode, scoring as
# a failed overtake with no indication why. That is the same class of silent
# dead end as the trigger_dist >= 1.5*acc_safe_d invariant, and it is closed
# the same way: with a bound the agent cannot tune past. The fastest car in
# the shipped scenario is config.slow_speed_max = 8.0 m/s.
MIN_RAMP_ENTRY_SPEED = 12.0

# An overtake may only START if the ego can stay at least this much faster than
# the car it is passing everywhere the manoeuvre will run -- including the
# offset (opposing-lane) path through any bend inside that zone. Not a
# preference: both recorded collisions were manoeuvres that ran into a corner
# whose speed profile dropped the ego BELOW the lead car (3.8 vs 4.9 m/s and
# 4.6 vs 5.1 m/s), which then caught back up. See _manoeuvre_zone_clear().
OVERTAKE_MIN_SPEED_ADVANTAGE = 2.0   # [m/s]

# ── Agent-tunable parameters: bounds are HARD (enforced by train.py) ─────────
# Widening these limits requires rechecking manoeuvre geometry, local look-ahead
# range, solver time, and the selected CARLA route.
PARAM_BOUNDS = {
    'cruise_speed':     (1.0, MAX_PREDICTED_SPEED),   # [m/s]
    'trigger_dist':     (11.0, 120.0),   # [m]
    'acc_safe_d':       (5.0,  15.0),   # [m]
    'acc_gain':         (0.05, 1.5),    # [-]
    # Raised 30 -> 32: at 30 m a 3.5 m ramp is a >4 m/s² manoeuvre at cruise
    # speed. 32 m is the most the straight overtake zone can absorb — see
    # MAX_STRAIGHT_ZONE_M and check_geometry_budget(). The ramp ALSO extends
    # itself toward this ceiling on demand (_required_ramp_length), so these
    # values are a floor on the manoeuvre, not its final length.
    'lc_length':        (8.0, 32.0),   # [m]
    'return_lc_length': (8.0, 32.0),   # [m]
    'pass_clear_dist':  (5.0,  15.0),   # [m]
    'return_front_gap': (12.0, 30.0),   # [m] base gap to next car before return
    # Reference cap only; not an achieved lateral-acceleration guarantee.
    # The 2.43 floor preserves the existing 12 m/s entry-speed geometry check
    # with 3.5 m lane width and 32 m ramps. Lower comfort values require a
    # different maneuver policy or longer available route geometry.
    'a_lat_max':        (2.43, MAX_LATERAL_ACCELERATION),    # [m/s²]
    'a_long_max':       (0.2, min(MAX_ACCELERATION, -MIN_ACCELERATION)),    # [m/s²]
    # 1.0 = overtaking allowed (default), 0.0 = FOLLOW-only mode: the ego
    # never leaves FOLLOW regardless of gap/trigger_dist. NOTE: trigger_dist
    # cannot express "never overtake" — it only shifts WHEN the manoeuvre
    # starts (larger = EARLIER, at a bigger gap), and the FOLLOW approach
    # controller always drives the gap down toward acc_safe_d, which sits
    # below trigger_dist by the invariant below — so with overtake_enabled
    # left at 1.0, the lane change is guaranteed to fire eventually no
    # matter how the other parameters are tuned. Use this switch instead.
    'overtake_enabled': (0.0,  1.0),    # [bool as 0.0/1.0]
    # Scale on the straight-road zone the corner gate insists on before it
    # lets an overtake START (_manoeuvre_zone_clear). 1.0 = the physical
    # estimate (pass travel at cruise + return ramp); below 1 accepts tighter
    # passes on shorter straights -- the 'drive fast' lever; above 1 waits
    # for more room. The floor keeps the gate from being switched off.
    'overtake_zone_factor': (0.7, 1.5),  # [-]
}

# acc_safe_d, pass_clear_dist and return_front_gap encode following/return
# spacing. They used to be a raise-only ratchet, which biased what a "fast"
# driver could ask for (closer following, an earlier return) even though the
# HARD floors in PARAM_BOUNDS, the runtime safety filter and the no-contact
# retention gate are what actually keep the car safe. The ratchet is gone; the
# floors stay. Kept as an empty set so nothing that imports the name breaks.
NON_DECREASING_SAFETY_PARAMS = set()


@dataclass
class PlannerParams:
    """Bounded behaviour constants of the fixed reference governor."""
    cruise_speed:     float = 15.0  # [m/s] target cruise; speed profile caps it in corners
    trigger_dist:     float = 25.0  # [m] live gap to slow vehicle that starts the LC
    acc_safe_d:       float = 10.0  # [m] gap the FOLLOW approach controller holds
    acc_gain:         float = 0.4   # [-] P-gain of the approach controller
    lc_length:        float = 22.0  # [m] arc-length of the cosine LEFT ramp
    return_lc_length: float = 20.0  # [m] arc-length of the cosine RIGHT (return) ramp
    pass_clear_dist:  float = 8.0   # [m] distance past the slow vehicle before returning
    return_front_gap: float = 15.0  # [m] minimum predicted gap ahead in return lane
    a_lat_max:        float = 3.0   # [m/s²] lateral-accel envelope: caps the
                                    # corner speed profile AND the lane-change
                                    # ramp. Was 1.5 while it only applied to
                                    # corners; at 1.5 the ramp cap would hold
                                    # the ego below the slow vehicle's own
                                    # speed and no overtake could complete.
    a_long_max:       float = 2.0   # [m/s²] longitudinal accel/decel of the profile
    overtake_enabled: float = 1.0   # [0.0/1.0] 0.0 = FOLLOW-only mode (never
                                    # changes lanes). See PARAM_BOUNDS note:
                                    # trigger_dist cannot express this.
    overtake_zone_factor: float = 1.0  # [-] corner-gate zone scale: <1 accepts
                                       # tighter passes, >1 waits for more room


def worst_case_manoeuvre_m(slow_vehicle_distance: float = 40.0) -> float:
    """Longest straight distance the overtake+return sequence can occupy over
    the whole tunable space. Mirrors carla_interface._straight_waypoints()."""
    return (slow_vehicle_distance
            - PARAM_BOUNDS['trigger_dist'][0]
            + PARAM_BOUNDS['lc_length'][1]
            + PARAM_BOUNDS['return_lc_length'][1]
            + PARAM_BOUNDS['pass_clear_dist'][1]
            + 10.0)


def check_geometry_budget(slow_vehicle_distance: float = 40.0,
                          lane_width: float = 3.5):
    """Raise if PARAM_BOUNDS let the manoeuvre run past the straight zone.

    Guards the coupling that is otherwise invisible: widening lc_length /
    return_lc_length / pass_clear_dist lengthens the synthetic straight
    overtake zone, and once that zone passes the real road's first bend the
    generated route drives off the pavement.
    """
    need = worst_case_manoeuvre_m(slow_vehicle_distance)
    if need > MAX_STRAIGHT_ZONE_M:
        raise ValueError(
            f'PARAM_BOUNDS need a {need:.0f} m straight overtake zone but the '
            f'route geometry supports {MAX_STRAIGHT_ZONE_M:.0f} m. Lower the '
            f'lc_length/return_lc_length/pass_clear_dist upper bounds, or '
            f'raise MAX_STRAIGHT_ZONE_M only after re-verifying the map.')

    # The other half of the coupling: the shortest a_lat_max the agent may
    # select must still let the ego enter a ramp faster than the car ahead.
    a_lat_floor = PARAM_BOUNDS['a_lat_max'][0]
    entry = PARAM_BOUNDS['lc_length'][1]*math.sqrt(
        2.0*a_lat_floor/(lane_width*math.pi**2))
    if entry < MIN_RAMP_ENTRY_SPEED:
        raise ValueError(
            f'a_lat_max lower bound {a_lat_floor} gives a ramp entry speed of '
            f'{entry:.1f} m/s, under MIN_RAMP_ENTRY_SPEED '
            f'({MIN_RAMP_ENTRY_SPEED} m/s): the pre-ramp speed cap would hold '
            f'the ego below the vehicle it is passing and FOLLOW would never '
            f'exit. Raise the a_lat_max lower bound or lc_length upper bound.')
    return need


def lane_change_a_lat(lane_width: float, ramp_length: float,
                      speed: float) -> float:
    """Peak lateral acceleration of the cosine lane-change ramp [m/s²].

    offset(s) = A/2 * (1 - cos(pi*s/L))  =>  |offset''|max = A*pi²/(2L²),
    so a_lat = v² * A*pi²/(2L²).
    """
    L = max(float(ramp_length), 1e-6)
    return float(speed)**2 * float(lane_width)*math.pi**2 / (2.0*L*L)


# ── Params file I/O + validation ─────────────────────────────────────────────

def load_params(path: str = PARAMS_FILE) -> PlannerParams:
    """Load finite, bounded params; invalid entries fall back to defaults."""
    p = PlannerParams()
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return p
            for fld in fields(PlannerParams):
                if fld.name in data:
                    try:
                        value = float(data[fld.name])
                    except (ValueError, TypeError, OverflowError):
                        continue
                    if not math.isfinite(value):
                        continue
                    lo, hi = PARAM_BOUNDS[fld.name]
                    value = float(np.clip(value, lo, hi))
                    if fld.name == 'overtake_enabled':
                        value = 1.0 if value >= 0.5 else 0.0
                    setattr(p, fld.name, value)
        except (OSError, ValueError, TypeError):
            pass
    p.trigger_dist = max(p.trigger_dist, 1.5*p.acc_safe_d)
    return p


def save_params(p: PlannerParams, path: str = PARAMS_FILE):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as f:
        json.dump(asdict(p), f, indent=2, allow_nan=False)
    os.replace(temporary, path)


def ensure_params_file(initial_cruise: float = None,
                       path: str = PARAMS_FILE) -> PlannerParams:
    """Create planner_params.json with defaults if absent (baseline run).
    initial_cruise seeds cruise_speed from config.reference_speed."""
    if not os.path.exists(path):
        p = PlannerParams()
        if initial_cruise is not None:
            lo, hi = PARAM_BOUNDS['cruise_speed']
            p.cruise_speed = float(np.clip(initial_cruise, lo, hi))
        save_params(p, path)
        return p
    return load_params(path)


def validate_update(current: PlannerParams, update: dict):
    """Apply an agent-proposed parameter update to `current`.
    Returns (new_params, applied: dict, notes: list[str]).
    - unknown keys are dropped (noted)
    - non-numeric values are dropped (noted)
    - values are clipped to PARAM_BOUNDS (noted if clipped)
    - safety invariant trigger_dist >= 1.5*acc_safe_d is enforced by
      RAISING trigger_dist (noted) — this is the verified dead end where
      the approach controller's equilibrium gap is reached before the
      trigger can ever fire and the lane change never starts.
    """
    notes, applied = [], {}
    p = PlannerParams(**asdict(current))
    for k, v in (update or {}).items():
        if k not in PARAM_BOUNDS:
            notes.append(f"dropped unknown planner param '{k}'")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            notes.append(f"dropped non-numeric planner param '{k}'={v!r}")
            continue
        if not math.isfinite(v):
            notes.append(f"dropped non-finite planner param '{k}'={v!r}")
            continue
        lo, hi = PARAM_BOUNDS[k]
        clipped = float(np.clip(v, lo, hi))
        if clipped != v:
            notes.append(f"clipped {k}: {v:g} -> {clipped:g} (bounds [{lo:g},{hi:g}])")
        if k == 'overtake_enabled':
            quantized = 1.0 if clipped >= 0.5 else 0.0
            if quantized != clipped:
                notes.append(f"quantized overtake_enabled: {clipped:g} -> {quantized:g}")
            clipped = quantized
        setattr(p, k, clipped)
        applied[k] = clipped

    min_trigger = 1.5 * p.acc_safe_d
    if p.trigger_dist < min_trigger:
        fixed = float(np.clip(min_trigger, *PARAM_BOUNDS['trigger_dist']))
        notes.append(f"invariant trigger_dist >= 1.5*acc_safe_d enforced: "
                     f"trigger_dist {p.trigger_dist:g} -> {fixed:g}")
        p.trigger_dist = fixed
        applied['trigger_dist'] = fixed
    return p, applied, notes


def curvature_speed_profile(geometry: list, max_speed: float,
                            a_lat_max: float, a_long_max: float,
                            spacing: float, min_speed: float = 1.5,
                            threshold: float = CURVATURE_NOISE_FLOOR) -> list:
    """Three-pass curvature-aware speed cap: v_max(s) such that following it
    keeps lateral accel under a_lat_max at every corner, WITH anticipatory
    braking before the corner (not a reactive cap at the apex).

    Standalone (not a PathPlanner method) so it can cap ANY vehicle's speed
    against the SAME cornering envelope the ego's reference uses --
    `max_speed` is the ceiling for whichever vehicle is asking, while
    a_lat_max/a_long_max stay the one shared physical envelope. Originally
    this logic lived only inside PathPlanner._add_speed_profile (which calls
    this with the ego's own cruise_speed as the ceiling); NPC speed control
    (carla_interface._control_slow) had NO curvature term at all -- a fleet
    car simply held its assigned target speed regardless of how sharp a
    corner was. Since a_lat_max forces the EGO below ~10 m/s on any corner
    tighter than roughly a 10 m radius (a routine city corner, not an edge
    case), and NPC cruise speeds sit at config.slow_speed_min/max (4-8 m/s),
    a car the ego had already passed and left behind would not slow with it
    and could rear-end it at the very first real bend. carla_interface.py's
    generate_waypoints()/set_route() bakes this cap into wps[idx][3] once per
    episode, and _control_slow() caps each fleet car's target speed against
    it every tick.
    """
    n = len(geometry)
    if n == 0:
        return []
    # Real-map route samples are not exactly uniform, especially through
    # junctions. Use measured segment lengths for curvature and the
    # longitudinal acceleration envelopes rather than assuming a fixed spacing.
    ds = np.full(n, max(spacing, 1e-3), dtype=float)
    for i in range(1, n):
        ds[i] = max(math.hypot(geometry[i][0]-geometry[i-1][0],
                               geometry[i][1]-geometry[i-1][1]), 1e-3)
    spd = [max_speed] * n

    # Apply the envelope to every nonzero curvature, including broad bends.
    # A fixed curvature threshold of .04 excluded radii above 25 m regardless
    # of speed: at 24 m/s a 40 m bend demands 14.4 m/s^2.
    #
    # REVERTED (twice) an attempt to special-case anomalously short segments
    # here, meant to guard against a hypothesised route-stitching artifact
    # (two near-duplicate points with a spurious yaw difference). Live
    # evidence did not support that theory: v_ref through the actual failing
    # stretch was smooth and physically reasonable (a normal ~10 m-radius
    # bend), so this per-segment formula was never the problem, and both
    # attempted guards carried real risk of their own (the second, safer
    # version was verified to be a no-op for normal geometry, but was still
    # unproven to help and added complexity for no measured benefit). If a
    # genuine route-geometry artifact is found again, characterise it against
    # a real captured route (interface.waypoints from an actual run) before
    # changing this function, not a synthetic guess.
    for i in range(n - 1):
        dyaw = math.atan2(math.sin(geometry[i+1][2]-geometry[i][2]),
                         math.cos(geometry[i+1][2]-geometry[i][2]))
        kappa = abs(dyaw) / ds[i+1]
        if kappa > threshold:
            spd[i] = min(max_speed, math.sqrt(a_lat_max/kappa))
    if n > 1:
        spd[-1] = min(spd[-1], spd[-2])

    # Pass 2: backward decel propagation — brake BEFORE the corner
    for i in range(n - 2, -1, -1):
        spd[i] = min(spd[i], math.sqrt(
            spd[i+1]**2 + 2.0*a_long_max*ds[i+1]))

    # Pass 3: forward accel propagation — bounded re-acceleration after
    for i in range(1, n):
        spd[i] = min(spd[i], math.sqrt(
            spd[i-1]**2 + 2.0*min(a_long_max, float(acceleration_limit(spd[i-1])))*ds[i]))

    return [max(0.0, min(max_speed, v)) for v in spd]


# ── The planner itself ───────────────────────────────────────────────────────

class PathPlanner:
    """Reference governor: waypoint window + curvature speed profile +
    lane-change state machine + approach-speed governor. Produces the
    (N+1, 6) reference window the MPC tracks. Heading-general: all lateral
    quantities are perpendicular projections on the local road heading,
    never fixed world-axis shifts."""

    # Lincoln MKZ body width ~1.86m; half-width + a small buffer for mirrors.
    # Insets the hard road-boundary constraint so it bounds the vehicle's
    # physical body, not just its centre reference point (verified in CARLA).
    VEHICLE_HALF_WIDTH = 1.0   # [m]

    def __init__(self, lane_width: float, waypoint_spacing: float):
        self.lane_width = float(lane_width)
        self.sp         = float(waypoint_spacing)
        self.params     = PlannerParams()
        self.waypoints: List[Tuple[float, float, float, float]] = []
        self._arc = None
        self.reset_state()

    # ── Per-episode setup ────────────────────────────────────────────────────

    def reset_state(self):
        """Reset the decision state for a fresh episode."""
        self._lc_state   = 'FOLLOW'
        self._lat_offset = None
        self._lc_prog    = 0.0
        self._lc_s0      = None
        self._lc_len     = None   # arc-length of the ramp currently running
        self._wp_idx     = 0
        self._ego_s      = None   # last located ego arc-length (_locate_ego
                                  # monotonicity guard — see there)
        self._return_blocked = False
        self._trigger_blocked = False      # corner gate refused a start this step
        self._trigger_blocked_reason = ''
        self._trigger_block_count = 0      # steps the gate held FOLLOW

    def set_route(self, geometry: list):
        """Take the route GEOMETRY (list of (x, y, yaw[, v]) tuples, built
        once by carla_interface) and apply the curvature speed profile with
        the CURRENT params — so a tuned cruise_speed / a_lat_max takes
        effect each episode without regenerating the geometry."""
        self.waypoints = self._add_speed_profile(
            [(w[0], w[1], w[2]) for w in geometry])
        self._kappa = self._route_curvature(self.waypoints)
        self._arc   = None
        self._wp_idx = 0

    @staticmethod
    def _route_curvature(wps: list) -> np.ndarray:
        """Per-waypoint centreline curvature |d(psi)/ds|, the same finite
        difference curvature_speed_profile() uses, kept so the trigger gate
        can look at the road AHEAD without recomputing it every step."""
        n = len(wps)
        k = np.zeros(n)
        for i in range(n-1):
            ds = max(math.hypot(wps[i+1][0]-wps[i][0], wps[i+1][1]-wps[i][1]), 1e-3)
            dyaw = math.atan2(math.sin(wps[i+1][2]-wps[i][2]),
                              math.cos(wps[i+1][2]-wps[i][2]))
            k[i] = abs(dyaw)/ds
        if n > 1:
            k[-1] = k[-2]
        return k

    def _manoeuvre_zone_clear(self, v: float, v_lead: float, gap: float):
        """Refuse to START an overtake that runs into a corner it cannot finish.

        The FOLLOW->LC_LEFT trigger checked the gap and the closing speed but
        never the road ahead, so a pass would begin on a straight and die in
        the next bend: the corner speed profile then slowed the ego below the
        car it was passing, which caught back up while the ego was in the
        opposing lane (validation 1001) or cutting back in front of it
        (tuning iteration 2). MAX_STRAIGHT_ZONE_M encodes the straight the
        manoeuvre needs as a static budget; this is the per-trigger check.

        Zone = pass travel + return ramp, with the pass run at cruise speed
        (the SHORTEST the manoeuvre can be, so this is the most permissive
        estimate; the outward ramp overlaps the closing and is not added
        twice). Along the zone the ego tracks a path offset by one lane width,
        and inside a bend that path is tighter than the centreline,
        kappa_eff = kappa / (1 - A*kappa), with speed cap sqrt(a_lat_max /
        kappa_eff). The start is allowed only if that cap stays at least
        OVERTAKE_MIN_SPEED_ADVANTAGE above the lead car everywhere in the zone.
        Returns (clear, reason)."""
        P = self.params
        arc = self._arc
        kappa = getattr(self, '_kappa', None)
        if arc is None or kappa is None or not len(self.waypoints):
            return False, 'route not located yet'
        v_pass = max(float(P.cruise_speed), float(v), 1.0)
        v_lead = max(float(v_lead), 0.0)
        closing = max(v_pass - v_lead, 0.5)
        relative = max(float(gap), 0.0) + float(P.pass_clear_dist) + 4.9
        zone = (v_pass*relative/closing
                + self._required_ramp_length(P.return_lc_length,
                                             self.lane_width, v_pass))
        # Preference scale (bounded [0.7, 1.5]); 1.0 leaves the estimate as is.
        zone *= float(getattr(P, 'overtake_zone_factor', 1.0))
        i0 = int(min(self._wp_idx, len(arc)-1))
        s0 = float(arc[i0])
        need = v_lead + OVERTAKE_MIN_SPEED_ADVANTAGE
        A = self.lane_width
        a_lat = max(float(P.a_lat_max), 0.1)
        j = i0
        while j < len(arc) and float(arc[j]) - s0 <= zone:
            k = float(kappa[j])
            if k > CURVATURE_NOISE_FLOOR:
                k_eff = k/(1.0 - A*k) if A*k < 1.0 else math.inf
                cap = 0.0 if not math.isfinite(k_eff) else math.sqrt(a_lat/k_eff)
                if cap < need:
                    return False, (f'corner R={1.0/k:.0f} m at +{float(arc[j])-s0:.0f} m '
                                   f'caps the offset path at {cap:.1f} m/s < lead '
                                   f'{v_lead:.1f}+{OVERTAKE_MIN_SPEED_ADVANTAGE:.0f} '
                                   f'(zone {zone:.0f} m, factor '
                                   f'{float(getattr(P, "overtake_zone_factor", 1.0)):g})')
            j += 1
        return True, ''

    def _add_speed_profile(self, geometry: list,
                            min_speed: float = 1.5,
                            threshold: float = CURVATURE_NOISE_FLOOR) -> list:
        """Three-pass curvature-aware speed profile: slows for corners
        BEFORE reaching them, instead of relying on the MPC to react to
        curvature at runtime. The straight overtake zone has ~zero curvature
        so cruise_speed survives there; only the real-road section (with
        turns) picks up reduced speeds. Uses params.cruise_speed,
        params.a_lat_max, params.a_long_max (agent-tunable)."""
        spd = curvature_speed_profile(
            geometry, max_speed=self.params.cruise_speed,
            a_lat_max=self.params.a_lat_max,
            a_long_max=self.params.a_long_max,
            spacing=self.sp, min_speed=min_speed, threshold=threshold)
        return [(g[0], g[1], g[2], spd[i]) for i, g in enumerate(geometry)]

    # ── Lane-change state machine ────────────────────────────────────────────
    #
    #   FOLLOW  : behind slow, same lane. Approach controller closes the gap
    #             toward acc_safe_d. Target = ego lane.
    #   LC_LEFT : live gap < trigger_dist. Cosine ramp target → left lane.
    #   PASS    : in the left lane, passing at full profile speed.
    #   LC_RIGHT: pass_clear_dist past the slow vehicle. Cosine ramp back.
    #   SETTLE  : back in the ego lane, following the real (curving) road.

    def _lc_state_machine(self, x0: np.ndarray, road_x: float, road_y: float,
                          road_yaw: float, v: float, dt: float) -> float:
        """Advance one step; return the current lateral OFFSET from the road
        centreline (0 = ego lane, +lane_width = left lane) — a scalar along
        the road-local LEFT perpendicular (sin(yaw), -cos(yaw)), so this
        generalises to any road heading."""
        P = self.params
        if self._lat_offset is None:
            self._lat_offset = 0.0
        has_slow = not np.isnan(x0[6])
        ego_x, ego_y, psi = float(x0[0]), float(x0[1]), float(x0[2])
        hx, hy = math.cos(psi), math.sin(psi)
        # Heading-relative longitudinal gap (not compass-relative).
        long_g = ((float(x0[6])-ego_x)*hx + (float(x0[7])-ego_y)*hy) if has_slow else 1e9
        # Lateral gap projected on the ego's own left perpendicular.
        lpx, lpy = math.sin(psi), -math.cos(psi)
        lat_g = abs((float(x0[6])-ego_x)*lpx + (float(x0[7])-ego_y)*lpy) if has_slow else 1e9
        # 2.0 here vs 2.5 in _approach_speed is deliberate hysteresis: the
        # trigger requires being clearly in-lane; the speed governor keeps
        # acting slightly wider so it doesn't flicker mid-transition.
        same_lane = lat_g < 2.0

        # Ego's OWN lateral offset from the centreline, on the ROAD's
        # perpendicular — this is what "reached the left lane" means.
        rpx, rpy = math.sin(road_yaw), -math.cos(road_yaw)
        ego_offset = (ego_x-road_x)*rpx + (ego_y-road_y)*rpy
        in_left    = abs(ego_offset - self.lane_width) < 0.5
        in_right   = abs(ego_offset) < 0.5
        ego_passed = long_g < -P.pass_clear_dist

        ramp_len  = self._lc_len or P.lc_length
        ramp_done = self._lc_prog >= ramp_len - 1e-6
        prev = self._lc_state
        self._return_blocked = False
        if   self._lc_state == 'FOLLOW':
            self._trigger_blocked = False
            if (P.overtake_enabled >= 0.5 and has_slow and same_lane
                    and 0 < long_g < self.effective_trigger_distance(v, float(x0[9]))):
                clear, why = self._manoeuvre_zone_clear(v, float(x0[9]), long_g)
                if clear:
                    self._lc_state = 'LC_LEFT'
                else:
                    # Keep following; the approach governor holds acc_safe_d.
                    self._trigger_blocked = True
                    self._trigger_blocked_reason = why
                    self._trigger_block_count += 1
        elif self._lc_state == 'LC_LEFT':
            if in_left or ramp_done: self._lc_state = 'PASS'
            # Abort (slow vanished): RAMP back via LC_RIGHT rather than
            # snapping the target — a step discontinuity in the reference is
            # a steering spike. NOTE: long_g < 0 (ego drawn level with/past
            # the slow car) used to also trigger this abort, but that is the
            # EXPECTED outcome of the approach controller closing the gap
            # while mid-ramp — treating it as an abort snapped the ego back
            # toward the slow car's lane right as it was alongside it.
            elif not has_slow: self._lc_state = 'LC_RIGHT'
        elif self._lc_state == 'PASS':
            # not has_slow: without it the machine could get stuck in PASS
            # forever if the slow actor vanished (long_g→1e9, never passed).
            # A return is allowed only if whichever vehicle is currently
            # nearest ahead in the original lane will still leave the bounded
            # front gap after the complete return ramp. This is generic: the
            # additional local block may represent car 3, car 8, or any future
            # fleet member selected by the interface.
            if ego_passed or not has_slow:
                if self._return_lane_clear(x0, v):
                    self._lc_state = 'LC_RIGHT'
                else:
                    self._return_blocked = True
        elif self._lc_state == 'LC_RIGHT':
            if in_right or ramp_done: self._lc_state = 'SETTLE'
        elif self._lc_state == 'SETTLE':
            # BUG FIX: this clause was missing entirely — SETTLE was a dead
            # end (no branch matched it, so _lc_state never changed again
            # once here). The FOLLOW->LC_LEFT trigger only fires from
            # 'FOLLOW', so with no way back, only ONE overtake could ever
            # happen per episode: correctly harmless in the single-overtake
            # base scenario (nothing downstream of SETTLE ever mattered),
            # but silently permanent in the race scenario the moment a
            # second car exists — ego would settle after car 1 and then
            # just follow every later car forever, since the trigger check
            # could never run again. SETTLE and FOLLOW already behave
            # identically everywhere else (lateral slew below, the speed
            # governor, plan_reference's else-branch) — this is a same-tick
            # passthrough, not a new behaviour.
            self._lc_state = 'FOLLOW'

        if self._lc_state != prev and self._lc_state in ('LC_LEFT', 'LC_RIGHT'):
            self._lc_s0   = self._lat_offset
            self._lc_prog = 0.0
            # Each ramp uses its OWN arc-length (both agent-tunable), then
            # EXTENDS itself if that length would breach a_lat_max at the
            # speed the ramp actually starts at. Lengthening the ramp is the
            # cheap lever — it costs no speed — so it is spent first; whatever
            # a_lat is left over after hitting the ceiling is taken out of
            # v_ref instead (see _lane_change_speed_caps).
            goal = self.lane_width if self._lc_state == 'LC_LEFT' else 0.0
            base = (P.lc_length if self._lc_state == 'LC_LEFT'
                    else P.return_lc_length)
            self._lc_len = self._required_ramp_length(
                base, abs(goal - self._lat_offset), v)

        # Max slope of the cosine ramp: peak pi*W/(2L). Slew-limits the
        # target in PASS/SETTLE so early-exit transitions (in_left/in_right
        # firing before ramp_done) can never step the reference.
        slew = (math.pi * self.lane_width /
                (2.0 * min(P.lc_length, P.return_lc_length))) * max(v, 0.0) * dt

        if self._lc_state in ('LC_LEFT', 'LC_RIGHT'):
            goal = self.lane_width if self._lc_state == 'LC_LEFT' else 0.0
            L = self._lc_len or P.lc_length
            self._lc_prog = min(self._lc_prog + max(v, 0.0)*dt, L)
            frac = self._lc_prog / L
            self._lat_offset = self._lc_s0 + (goal-self._lc_s0)*0.5*(1-math.cos(math.pi*frac))
        elif self._lc_state == 'PASS':
            err = self.lane_width - self._lat_offset
            self._lat_offset += float(np.clip(err, -slew, slew))
        else:   # FOLLOW / SETTLE
            err = 0.0 - self._lat_offset
            self._lat_offset += float(np.clip(err, -slew, slew))

        self._lat_offset = float(np.clip(self._lat_offset, -0.4, self.lane_width + 0.4))
        return self._lat_offset

    def effective_trigger_distance(self, ego_speed: float, target_speed: float) -> float:
        """Center separation needed before a speed-dependent passing maneuver.

        The tunable trigger is a minimum preference. Reserve body clearance,
        closing travel over a complete ramp plus 0.5 s, and braking distance
        to match the lead speed. This is a planning guard, not a collision proof.
        """
        speed = max(float(ego_speed), 0.)
        lead = max(float(target_speed), 0.)
        closing = max(speed-lead, 0.)
        length = self._required_ramp_length(self.params.lc_length, self.lane_width, speed)
        duration = length/max(speed, 1.) + .5
        braking = max(speed*speed-lead*lead, 0.)/(2.*max(self.params.a_long_max,.2))
        clearance = 4.9 + max(2., self.params.acc_safe_d-4.9)
        return max(self.params.trigger_dist, clearance+closing*duration,
                   clearance+closing*.5+braking)

    def _required_ramp_length(self, base_len: float, amplitude: float,
                              v: float) -> float:
        """Ramp arc-length that keeps peak lateral accel within a_lat_max.

        From a_lat = v²*A*pi²/(2L²) <= a_lat_max:
            L >= v * sqrt(A*pi² / (2*a_lat_max))

        Never shorter than the agent's own lc_length, and never longer than
        PARAM_BOUNDS' ceiling — that ceiling is exactly what
        carla_interface._straight_waypoints() sizes the straight overtake zone
        from, so an adaptive ramp can never run off the end of it.
        """
        a_lat = max(float(self.params.a_lat_max), 0.1)
        amplitude = max(float(amplitude), 1e-6)
        needed = abs(float(v))*math.sqrt(amplitude*math.pi**2 / (2.0*a_lat))
        ceiling = PARAM_BOUNDS['lc_length'][1]
        return float(min(max(float(base_len), needed), ceiling))

    def ramp_entry_speed(self) -> float:
        """Fastest speed at which the LONGEST permitted ramp still respects
        a_lat_max. Inverting a_lat = v²*A*pi²/(2L²) at L = the ceiling:

            v = L_ceiling * sqrt(2*a_lat_max / (A*pi²))
        """
        ceiling = PARAM_BOUNDS['lc_length'][1]
        return ceiling*math.sqrt(2.0*max(float(self.params.a_lat_max), 0.1)
                                 / (self.lane_width*math.pi**2))

    def _ramp_approach_caps(self, x0: np.ndarray, N: int,
                            dt: float) -> np.ndarray:
        """Brake BEFORE the lane change, not during it.

        Capping v_ref only once the ramp is running does not work: the ramp
        lasts ~2 s at cruise speed, which is not enough to shed the speed the
        curvature limit demands, so the peak a_lat still lands at the ramp
        entry. This is the same backward decel propagation _add_speed_profile
        already does for corners (Pass 2) — v_allowed = sqrt(v_entry² +
        2*a_long_max*d) over the distance d still remaining before the
        trigger fires — applied to the lane change instead of to a corner.

        Inactive unless a lane change is actually pending: FOLLOW, overtaking
        enabled, a target ahead in this lane, and an entry speed below cruise.
        """
        none = np.full(N+1, np.inf)
        P = self.params
        if P.overtake_enabled < 0.5 or self._lc_state != 'FOLLOW':
            return none
        if len(x0) < 10 or not np.isfinite(x0[6]):
            return none
        v_entry = self.ramp_entry_speed()
        if v_entry >= P.cruise_speed:
            return none            # geometry already fits at full speed

        psi = float(x0[2])
        hx, hy = math.cos(psi), math.sin(psi)
        lpx, lpy = math.sin(psi), -math.cos(psi)
        dx, dy = float(x0[6])-float(x0[0]), float(x0[7])-float(x0[1])
        long_g = dx*hx + dy*hy
        lat_g  = abs(dx*lpx + dy*lpy)
        if long_g <= 0.0 or lat_g > 2.0:
            return none            # not the car we are about to pass

        closing = max(float(x0[3]) - float(x0[9]), 0.0)
        d0 = max(long_g - self.effective_trigger_distance(float(x0[3]), float(x0[9])), 0.0)
        d  = np.maximum(d0 - closing*np.arange(N+1)*dt, 0.0)
        return np.sqrt(v_entry**2 + 2.0*max(P.a_long_max, 0.1)*d)

    def _lane_change_speed_caps(self, curvatures: np.ndarray) -> np.ndarray:
        """v_ref ceiling per horizon sample from the ramp's own curvature.

        The second half of the a_lat_max fix. _required_ramp_length() spends
        the cheap lever first, but the ramp cannot grow past the straight
        zone's budget, so at high cruise speed some lateral acceleration is
        still left over. This takes that remainder out of the speed reference
        using the SAME rule the corner speed profile already uses,
        v = sqrt(a_lat_max / kappa) — so both curvature sources are governed
        by one envelope instead of one being silently exempt.
        """
        a_lat = max(float(self.params.a_lat_max), 0.1)
        k = np.abs(np.asarray(curvatures, dtype=float))
        caps = np.full(k.shape, np.inf)
        active = k > 1e-9
        caps[active] = np.sqrt(a_lat / k[active])
        return caps

    def _return_lane_clear(self, x0: np.ndarray, ego_speed: float) -> bool:
        """Check locally observed vehicles before starting ``LC_RIGHT``.

        The current active target and the nearest additional local vehicle are
        both scanned. Vehicles behind the ego cannot block a front-gap check.
        The closing-distance term predicts the gap at the end of the return
        ramp without introducing a separate behaviour-planning layer.
        """
        if self._arc is None or not len(self.waypoints):
            return False
        ego_s = float(self._arc[min(self._wp_idx, len(self._arc)-1)])
        # Use the ramp length the return will ACTUALLY run at, not the raw
        # param: _required_ramp_length() extends it to respect a_lat_max, and
        # a longer ramp takes longer, so the raw param under-estimates the
        # exposure window this gap check is protecting.
        return_len = self._required_ramp_length(
            self.params.return_lc_length,
            abs(self._lat_offset or self.lane_width), ego_speed)
        return_time = return_len/max(ego_speed, 1.0) + 0.5
        start = max(0, self._wp_idx-30)
        end = min(len(self.waypoints), self._wp_idx+80)
        for idx in range(6, len(x0)-3, 4):
            block = np.asarray(x0[idx:idx+4], dtype=float)
            if not np.all(np.isfinite(block)):
                continue
            sx, sy, _, slow_speed = map(float, block)
            j = min(range(start, end), key=lambda q: math.hypot(
                self.waypoints[q][0]-sx, self.waypoints[q][1]-sy))
            route_x, route_y, route_yaw = self.waypoints[j][:3]
            left_x, left_y = math.sin(route_yaw), -math.cos(route_yaw)
            lane_offset = ((sx-route_x)*left_x + (sy-route_y)*left_y)
            # Only actors occupying the original/right lane affect re-entry.
            if abs(lane_offset) > 0.5*self.lane_width:
                continue
            gap = float(self._arc[j]-ego_s)
            if gap <= 0.0:
                required_rear = self.params.pass_clear_dist + max(slow_speed-ego_speed, 0.)*return_time
                if -gap < required_rear:
                    return False
                continue
            closing = max(float(ego_speed)-slow_speed, 0.0)
            required_now = self.params.return_front_gap + closing*return_time
            if gap < required_now:
                return False
        return True

    def _approach_speed(self, x0: np.ndarray, v_path: float) -> float:
        """Approach-speed governor: closes the gap toward acc_safe_d while
        FOLLOW-ing in the same lane. Bypassed once actively overtaking
        (PASS/LC_RIGHT) — it was found to incorrectly throttle the ego
        mid-manoeuvre whenever the lateral gap was still < 2.5m."""
        P = self.params
        if self._lc_state in ('PASS', 'LC_RIGHT') or np.isnan(x0[6]):
            return v_path
        psi = float(x0[2])
        lpx, lpy = math.sin(psi), -math.cos(psi)
        lat = abs((float(x0[6])-float(x0[0]))*lpx + (float(x0[7])-float(x0[1]))*lpy)
        hx, hy = math.cos(psi), math.sin(psi)
        lng = (float(x0[6])-float(x0[0]))*hx + (float(x0[7])-float(x0[1]))*hy
        if lat > 2.5 or lng < 0:
            return v_path
        v = float(x0[9]) + P.acc_gain*(lng - P.acc_safe_d)
        return float(np.clip(v, 0.0, v_path))

    def _locate_ego(self, x: float, y: float) -> float:
        """Update the MONOTONIC nearest-waypoint index and return the ego's
        own arc-length position s0, for _reference_window() to walk forward
        from.

        Two things were true of the previous version of this step (folded
        into what is now _reference_window, and re-run there on every one of
        plan_reference()'s several per-step calls): it searched for the
        nearest waypoint, then projected (x, y) perpendicularly onto
        whichever of the two adjacent segments — [j-1, j] or [j, j+1] — gave
        the smaller distance, for sub-waypoint origin precision. On a real,
        non-uniformly-spaced road (CARLA topology edges densified
        independently, real junctions, real lane-section boundaries) that
        choice is not reliable: a long BEHIND segment can out-compete a short
        AHEAD one on raw perpendicular distance alone even once the nearest-
        waypoint search has already correctly moved past it, projecting s0
        BACKWARD below where the ego already was one step ago. Confirmed
        against a live trace: X_ref[0] repeated the same point for 2-3
        control steps, then jumped 2-3x a normal step, while the ego's own
        position advanced smoothly throughout — cross-track error grew, the
        MPC's road-corridor constraint went infeasible, and the fallback-
        braking cascade that followed is what looked like "stops at the
        curvature."

        Fixed by two changes together, not either alone:
          1. Run the search+projection ONCE per plan_reference() call (here),
             not once per _reference_window() call — _reference_window() is
             now a pure function of the s0 returned, callable any number of
             times afterward without perturbing this search. (A known-
             working, simpler implementation of this planner sidesteps the
             whole question by not projecting at all — snapping s0 to the
             nearest waypoint's own arc value — which is simpler and immune
             to the regression below, at the cost of up to half a waypoint's
             origin precision on every step, not just an occasional one. That
             was tried here first; reverted for exactly that reason.)
          2. Clamp s0 to be non-decreasing across calls (self._ego_s). The
             regression above is, precisely, s0 going backward — the ego
             cannot itself reverse along the route, so a MONOTONIC s0 is a
             correctness requirement, not a smoothing heuristic.
        """
        wps = self.waypoints
        n_wp = len(wps)
        if self._arc is None:
            arc = np.zeros(n_wp)
            for i in range(1, n_wp):
                arc[i] = arc[i-1] + math.hypot(wps[i][0]-wps[i-1][0],
                                               wps[i][1]-wps[i-1][1])
            self._arc = arc
        arc = self._arc

        end = min(n_wp, self._wp_idx + 60)
        best_d = math.hypot(wps[self._wp_idx][0]-x, wps[self._wp_idx][1]-y)
        best_j = self._wp_idx
        for j in range(self._wp_idx, end):
            d = math.hypot(wps[j][0]-x, wps[j][1]-y)
            if d < best_d:
                best_d = d; best_j = j
        self._wp_idx = best_j

        # Sub-waypoint projection onto the adjacent segment, for origin
        # precision — computed once here, not per _reference_window() call.
        candidates = []
        for q in range(max(0, best_j-1), min(n_wp-1, best_j+1)):
            ax, ay = wps[q][:2]
            bx, by = wps[q+1][:2]
            dx, dy = bx-ax, by-ay
            denom = dx*dx + dy*dy
            frac = float(np.clip(((x-ax)*dx+(y-ay)*dy)/max(denom, 1e-12), 0., 1.))
            distance = math.hypot(x-ax-frac*dx, y-ay-frac*dy)
            candidates.append((distance, arc[q]+frac*(arc[q+1]-arc[q])))
        s0 = min(candidates)[1] if candidates else float(arc[best_j])

        # Monotonicity guard: the ego cannot reverse along the route, so s0
        # cannot legitimately decrease step to step. This is what actually
        # closes the failure above (a projection landing behind where the
        # ego already was) — it is not merely a smoothing choice.
        if self._ego_s is not None:
            s0 = max(s0, self._ego_s)
        self._ego_s = s0
        return s0

    def _reference_window(self, s0: float, N: int, dt: float,
                          speeds=None) -> np.ndarray:
        """Arc-length lookahead window (N+1, 4) = [x, y, yaw, v] from
        self.waypoints, walking FORWARD from s0 (see _locate_ego). Pure
        function of its arguments and self._arc/self.waypoints — it does not
        re-search or mutate self._wp_idx, so plan_reference() can call it
        repeatedly (once per candidate speed profile) without the result
        depending on how many times it was already called this step."""
        wps = self.waypoints
        n_wp = len(wps)
        arc = self._arc
        window = np.zeros((N+1, 4))
        # Start at the segment that actually CONTAINS s0, found by arc-length
        # rather than seeded from self._wp_idx.
        #
        # _wp_idx is the NEAREST waypoint, which is the one AHEAD as soon as
        # the ego passes a segment's midpoint — and since the walk below only
        # moves forward, it could never step back to the containing segment.
        # frac then clipped a negative offset to 0 and the sample snapped
        # onto wps[_wp_idx], discarding the sub-waypoint precision
        # _locate_ego had just computed: on a 2 m-spaced route, ego positions
        # 1.1, 1.4 and 1.8 m all produced reference origin 2.0 m, freezing
        # the reference while the ego kept moving and then jumping a full
        # spacing. Regression: check_reference_origin_tracks_ego_continuously.
        j = int(np.clip(np.searchsorted(arc, s0, side='right') - 1,
                        0, max(n_wp-2, 0)))
        s_k = s0
        for k in range(N+1):
            # Advance to the segment containing s_k, then INTERPOLATE inside
            # it. Snapping to wps[j] quantised the reference to
            # waypoint_spacing (2.0 m) while the horizon advances v*dt
            # (1.5 m at cruise_speed=15), so consecutive horizon samples
            # repeatedly landed on the SAME waypoint: the MPC saw a position
            # reference that alternated between standing still and jumping
            # 2 m, against a smooth heading and speed reference.
            while j < n_wp-2 and arc[j+1] <= s_k:
                j += 1
            if j < n_wp-1:
                span = max(arc[j+1]-arc[j], 1e-6)
                frac = float(np.clip((s_k-arc[j])/span, 0.0, 1.0))
                a, b = wps[j], wps[j+1]
                dyaw = math.atan2(math.sin(b[2]-a[2]), math.cos(b[2]-a[2]))
                window[k] = [a[0] + frac*(b[0]-a[0]),
                             a[1] + frac*(b[1]-a[1]),
                             a[2] + frac*dyaw,
                             a[3] + frac*(b[3]-a[3])]
            else:
                wp = wps[n_wp-1]
                window[k] = [wp[0], wp[1], wp[2], wp[3]]
            s_k += max(float(window[k][3] if speeds is None else speeds[k]), 0.0)*dt
        return window

    def _preview_lat_offsets(self, speeds: np.ndarray, dt: float):
        """Preview the current lane-change ramp without mutating planner state.

        The previous implementation copied the same current road point and
        offset across the entire MPC horizon, turning the tracking controller
        into a reactive controller.  This method exposes the future cosine
        ramp so the MPC can anticipate steering demand.

        Returns ``(offsets, slopes, curvatures)``: the lateral offset at each
        horizon sample, the ANALYTIC d(offset)/ds there, and the resulting
        path curvature. Slope and curvature are returned rather than
        differenced out of ``offsets`` afterwards because a finite difference
        is one-sided at k=0 — precisely the sample whose psi_ref the MPC acts
        on, and whose curvature sets this step's speed cap.
        """
        n = len(speeds)
        out = np.full(n, float(self._lat_offset or 0.0))
        slopes = np.zeros(n)
        curves = np.zeros(n)
        state = self._lc_state
        offset = float(self._lat_offset or 0.0)
        prog = float(self._lc_prog)
        s0 = float(self._lc_s0 if self._lc_s0 is not None else offset)
        length = float(self._lc_len or (
            self.params.lc_length if state == 'LC_LEFT'
            else self.params.return_lc_length))

        def ramp_slope(st, progress):
            """d(offset)/ds of the cosine ramp at this arc-progress."""
            goal = self.lane_width if st == 'LC_LEFT' else 0.0
            L = max(length, 1e-6)
            return ((goal-s0)*0.5*(math.pi/L)
                    * math.sin(math.pi*min(progress, L)/L))

        def ramp_curvature(st, progress, slope):
            """Path curvature of the ramp: y'' / (1 + y'^2)^{3/2}."""
            goal = self.lane_width if st == 'LC_LEFT' else 0.0
            L = max(length, 1e-6)
            second = ((goal-s0)*0.5*(math.pi/L)**2
                      * math.cos(math.pi*min(progress, L)/L))
            return second / (1.0 + slope*slope)**1.5

        converge_slope = (math.pi*self.lane_width /
                          (2.0*min(self.params.lc_length,
                                   self.params.return_lc_length)))
        if state in ('LC_LEFT', 'LC_RIGHT'):
            slopes[0] = ramp_slope(state, prog)
            curves[0] = ramp_curvature(state, prog, slopes[0])
        elif state == 'PASS':
            slopes[0] = math.copysign(converge_slope,
                                      self.lane_width-offset) if abs(
                                          self.lane_width-offset) > 1e-9 else 0.0
        else:
            slopes[0] = math.copysign(converge_slope, -offset) if abs(
                offset) > 1e-9 else 0.0

        for k in range(1, n):
            v = max(float(speeds[k-1]), 0.0)
            if state in ('LC_LEFT', 'LC_RIGHT'):
                goal = self.lane_width if state == 'LC_LEFT' else 0.0
                prog = min(prog + v*dt, length)
                frac = prog / max(length, 1e-6)
                offset = s0 + (goal-s0)*0.5*(1.0-math.cos(math.pi*frac))
                slopes[k] = ramp_slope(state, prog)
                curves[k] = ramp_curvature(state, prog, slopes[k])
                if prog >= length - 1e-9:
                    state = 'PASS' if state == 'LC_LEFT' else 'SETTLE'
            elif state == 'PASS':
                # Slew-limited, exactly like the live state machine. Assigning
                # self.lane_width outright put a step of up to 0.5m between
                # k=0 and k=1 whenever PASS was entered early via `in_left`
                # (which only requires |offset - lane_width| < 0.5) — a step
                # in the horizon that the real reference never takes, and a
                # direct steering spike. The live path slew-limits here; the
                # preview did not.
                step = converge_slope*v*dt
                delta = float(np.clip(self.lane_width-offset, -step, step))
                offset += delta
                slopes[k] = delta/max(v*dt, 1e-9)
            else:
                # FOLLOW/SETTLE preview converges to the route centre without
                # introducing a discontinuity after an early ramp transition.
                step = converge_slope*v*dt
                delta = float(np.clip(-offset, -step, step))
                offset += delta
                slopes[k] = delta/max(v*dt, 1e-9)
            out[k] = float(np.clip(offset, -0.4, self.lane_width+0.4))
        # curves[k] is left at 0.0 (its init value) for every sample NOT
        # inside an actual LC_LEFT/LC_RIGHT ramp -- i.e. for FOLLOW/PASS/SETTLE.
        #
        # This used to be backfilled with a finite difference of `slopes`
        # instead. That was wrong: in those branches `slopes[k]` is the slope
        # of a SLEW-RATE-LIMITED CONVERGENCE toward the lane centre/width, a
        # numerical smoothing device for the MPC preview, not a bend in the
        # path. It sits at a constant +-converge_slope while still slewing,
        # then drops abruptly the one step the offset actually reaches its
        # target. That single-step drop read as enormous curvature, and
        # because the offset is within one horizon's reach of its target for
        # almost the ENTIRE episode (only the ~2s spent actively ramping is
        # exempt), _lane_change_speed_caps() capped v_ref on a phantom bend
        # nearly every step, not just during lane changes -- the v_ref
        # sawtooth this was reported against. Regression:
        # check_no_phantom_curvature_outside_ramp in offline_checks.py.
        return out, slopes, curves

    # ── Main entry point ─────────────────────────────────────────────────────

    def plan_reference(self, x0: np.ndarray, N: int, dt: float) -> np.ndarray:
        """Called with active target at 6:10 and optional local actor at 10:14.
        Returns x_ref (N+1, 6) = [x_target, y_ref, psi_ref, v_ref,
        road_lo, road_hi]. road_lo/road_hi are the HARD physical road
        bounds, expressed as an allowed cte range RELATIVE TO
        (x_target, y_ref) at that step — mpc_controller.py can enforce
        road_lo <= cte <= road_hi as a genuine constraint regardless of
        what the lane-change target itself is doing."""
        v_ego = max(float(x0[3]), 0.0)

        # Locate the ego EXACTLY ONCE this step (see _locate_ego) — every
        # _reference_window() call below reuses this same s0/self._wp_idx.
        s0 = self._locate_ego(float(x0[0]), float(x0[1]))
        xy_window = self._reference_window(s0, N, dt)
        wp0 = self.waypoints[self._wp_idx]
        road_x, road_y, road_yaw = float(wp0[0]), float(wp0[1]), float(wp0[2])

        lat_offset = self._lc_state_machine(x0, road_x, road_y, road_yaw, v_ego, dt)

        # Approach-speed governor: CAP the per-step curvature speed profile,
        # never overwrite it — flattening v_ref to a scalar would erase the
        # corner-braking preview from the horizon and make the MPC purely
        # reactive on speed.
        v_path0 = float(xy_window[0, 3])
        v_app   = self._approach_speed(x0, v_path0)
        if v_app < v_path0 - 1e-9:   # governor binding → cap the preview
            xy_window[:, 3] = np.minimum(xy_window[:, 3], v_app)
        # otherwise leave the profile untouched (a rising post-corner
        # profile must stay visible across the horizon).

        # Speed caps change where future samples lie. Resample both route
        # geometry and the lateral preview using the final governed speeds.
        # Keep successive caps conservative; do not raise an ACC stop to .5.
        speeds = xy_window[:, 3].copy()
        approach_caps = self._ramp_approach_caps(x0, N, dt)
        for _ in range(4):
            _, _, curves = self._preview_lat_offsets(speeds, dt)
            governed = np.minimum(speeds, np.minimum(
                self._lane_change_speed_caps(curves), approach_caps))
            xy_window = self._reference_window(s0, N, dt, speeds=governed)
            updated = np.minimum(governed, xy_window[:, 3])
            if np.allclose(updated, speeds, atol=1e-8, rtol=0.):
                speeds = updated
                break
            speeds = updated
        xy_window = self._reference_window(s0, N, dt, speeds=speeds)
        xy_window[:, 3] = speeds
        lat_offsets, _, _ = self._preview_lat_offsets(speeds, dt)

        # Offset EACH future route waypoint by its own previewed lane-change
        # offset and local yaw. This preserves longitudinal lookahead on turns.
        if np.any(np.abs(lat_offsets) > 1e-9):
            yaw = xy_window[:, 2]
            xy_window[:, 0] += lat_offsets*np.sin(yaw)
            xy_window[:, 1] -= lat_offsets*np.cos(yaw)

        # Column 2 remains road yaw: MPC road bounds use that frame.
        # A separate heading target requires a separate interface field.

        # Physical road bounds: paved width spans both lanes,
        # [-half_lane_width, lane_width+half_lane_width] relative to the
        # CENTRELINE, inset by VEHICLE_HALF_WIDTH so the constraint bounds
        # the vehicle BODY (verified in CARLA: the left wheel crossed the
        # boundary despite a centre-only constraint being satisfied), then
        # shifted by -lat_offset to express relative to the TARGET actually
        # in this window, since cte is measured against that target.
        half_lw = self.lane_width / 2.0
        margin  = self.VEHICLE_HALF_WIDTH
        road_lo = -half_lw + margin - lat_offsets
        road_hi = (self.lane_width + half_lw) - margin - lat_offsets

        window = np.zeros((N+1, 6))
        window[:, :4] = xy_window
        window[:, 4]  = road_lo
        window[:, 5]  = road_hi
        return window
