"""Fixed reference MPC for bounded, parameter-only preference tuning.

The agent may update ``mpc_params.json`` but must not rewrite this file.
``x0`` contains ego state, the active target, and at most one additional
locally relevant vehicle.  Only vehicles that can matter within the MPC
horizon are included in its optimization.
"""
import math
import warnings

import numpy as np
from scipy.optimize import minimize

from mpc_params import load_mpc_params
from vehicle_limits import (MAX_PREDICTED_SPEED, MAX_ACCELERATION, MIN_ACCELERATION,
                            MAX_LATERAL_ACCELERATION, WHEELBASE, acceleration_limit)

MAX_STEER = 1.22
MAX_ACC = MAX_ACCELERATION
MAX_BRK = MIN_ACCELERATION
MAX_STEER_RATE = 2.0       # rad/s; assumed command-rate bound, not identified
MAX_JERK = 8.0             # m/s^3

BRAKE_RELEASE_SPEED = 2.0   # m/s; below this the jerk limit no longer
                            # restrains RELEASING the brake (see
                            # rate_constraint)

LATENCY = 0.2              # [s] ACTUATION lag, measured: commanded ax -> achieved
                           # dv/dt peaks in cross-correlation at +0.20 s (median over
                           # 8 episodes). Was 0.0 on the reasoning that synchronous
                           # CARLA does not advance while solving -- true for compute
                           # latency, but the pedal -> engine/brake -> acceleration
                           # chain still takes ~2 ticks. Unmodelled, that delay plus
                           # the pedal-map gain error was the 0.55 Hz speed limit cycle.


def reference_fallback(x_state, reference):
    """On solver failure, brake and follow a short reference lookahead."""
    from vehicle_limits import WHEELBASE
    x,y,yaw,speed=map(float,x_state[:4])
    distances=np.hypot(reference[:,0]-x,reference[:,1]-y)
    idx=int(np.argmin(np.abs(distances-max(3.,.8*speed))))
    dx,dy=reference[idx,0]-x,reference[idx,1]-y
    alpha=math.atan2(dy,dx)-yaw
    delta=-math.atan2(2.*WHEELBASE*math.sin(alpha),max(distances[idx],1.))
    acceleration=-2. if speed>2. else 0.
    lateral_cap=math.atan(MAX_LATERAL_ACCELERATION*WHEELBASE/max(speed*speed,1.))
    delta=float(np.clip(delta,-min(MAX_STEER,lateral_cap),min(MAX_STEER,lateral_cap)))
    return np.array([delta,acceleration])


# ── Soft (slack) corridor and clearance ───────────────────────────────────
# The road corridor and obstacle-clearance blocks carry an L1 exact-penalty
# slack:  l_k - s <= cte_k <= u_k + s   and   eps_jk >= e_min - s'.
# With the penalty large in the seed-scaled objective the solution is
# IDENTICAL to the hard constraint whenever that is feasible, and degrades
# minimally instead of returning "infeasible" -- which handed control to a
# pure-pursuit fallback that knows nothing about the road or the obstacles.
# Slack values are reported in last_status; a clearance slack > 0 means the
# optimiser planned inside the hard ellipse and the evaluator must treat it
# as a near-miss, not as a clean solve.
SLACK_PENALTY_REL = 10.0   # per unit slack, in seed-scaled objective units
ROAD_SLACK_MAX    = 5.0    # [m] the corridor may give at most this much


class MPCController:
    def __init__(self):
        params = load_mpc_params()
        self.model = 'kinematic'
        self.N = params.N
        self.Q_cte = params.Q_cte
        self.Q_psi = params.Q_psi
        self.Q_v = params.Q_v
        self.R_steer = params.R_steer
        self.R_acc = params.R_acc
        self.dR_steer = params.dR_steer
        self.dR_acc = params.dR_acc
        self.slow_W = params.obstacle_W
        self.slow_long_radius = 7.0
        self.slow_lat_radius = 2.3
        self.hard_ellipse_min = 1.0
        self.a_lat_max = MAX_LATERAL_ACCELERATION
        self._prev_u = None
        self.last_status = {'success': False, 'max_violation': math.inf,
                            'message': 'not solved'}

    @staticmethod
    def _step_kinematic(X, Y, psi, v, delta, ax, dt):
        return (X + v*math.cos(psi)*dt,
                Y + v*math.sin(psi)*dt,
                psi - v/WHEELBASE*math.tan(delta)*dt,
                v + ax*dt)

    def _step(self, X, Y, psi, v, delta, ax, dt):
        return self._step_kinematic(X, Y, psi, v, delta, ax, dt)

    def _latency(self, x0, u_prev):
        if LATENCY <= 0.0:
            return tuple(float(x0[i]) for i in range(4))
        vx = max(float(x0[3]), 0.1)
        X, Y, psi, v = self._step(float(x0[0]), float(x0[1]), float(x0[2]), vx,
                                  float(u_prev[0]), float(u_prev[1]), LATENCY)
        # The real vehicle cannot reverse under braking -- CARLA clamps at 0.
        # Without this clamp a latched -5 m/s^2 brake at 0.8 m/s predicts
        # -0.2 m/s, and the speed-floor constraint then makes the whole solve
        # infeasible (regression: check_stop_after_emergency_brake).
        return X, Y, psi, max(v, 0.0)

    @staticmethod
    def _npc_candidates(x0, X0, Y0):
        candidates = []
        for idx in range(6, len(x0)-3, 4):
            sx, sy, syaw, svx = map(float, x0[idx:idx+4])
            if not all(map(math.isfinite, (sx, sy, syaw, svx))):
                continue
            candidates.append((math.hypot(sx-X0, sy-Y0), sx, sy, syaw, svx))
        candidates.sort(key=lambda item: item[0])
        return candidates

    def solve(self, x0, x_ref, u_prev, dt):
        N = int(self.N)
        if x_ref.shape[0] < N+1:
            x_ref = np.vstack([x_ref,
                               np.tile(x_ref[-1], (N+1-len(x_ref), 1))])
        refs = np.asarray(x_ref[:N+1], dtype=float)
        # Position tangents track the offset path; road yaw remains the frame
        # for corridor constraints. Zero-length reference segments use road yaw.
        heading_refs = refs[:, 2].copy()
        differences = np.diff(refs[:, :2], axis=0)
        moving = np.linalg.norm(differences, axis=1) > 1e-5
        heading_refs[:-1][moving] = np.arctan2(differences[moving, 1], differences[moving, 0])
        if moving[-1]: heading_refs[-1] = heading_refs[-2]
        X0, Y0, psi0, v0 = self._latency(x0, u_prev)

        slow_pts_list = []
        # Relevance is tied to the actual prediction horizon rather than the
        # total simulated fleet.  The extra radius covers the vehicle body and
        # one terminal safety margin beyond the nominal ego travel distance.
        relevance_distance = max(12.0, max(v0, 1.0)*N*dt
                                 + self.slow_long_radius + 2.0)
        for dist, sx, sy, syaw, svx in self._npc_candidates(x0, X0, Y0):
            if dist <= relevance_distance:
                slow_pts_list.append([
                    (sx + svx*math.cos(syaw)*k*dt,
                     sy + svx*math.sin(syaw)*k*dt)
                    for k in range(N+1)
                ])

        up0, ua0 = map(float, u_prev)
        slR = float(self.slow_long_radius)
        laR = float(self.slow_lat_radius)

        def rollout(u):
            d_seq, a_seq = u[:N], u[N:2*N]
            Vs = np.r_[v0, v0 + np.cumsum(a_seq)*dt]
            Ps = np.r_[psi0, psi0 - np.cumsum(Vs[:-1]*np.tan(d_seq))*dt/WHEELBASE]
            Xs = np.r_[X0, X0 + np.cumsum(Vs[:-1]*np.cos(Ps[:-1]))*dt]
            Ys = np.r_[Y0, Y0 + np.cumsum(Vs[:-1]*np.sin(Ps[:-1]))*dt]
            return Xs, Ys, Ps, Vs

        def objective(u):
            d_seq, a_seq = u[:N], u[N:2*N]
            Xs, Ys, Ps, Vs = rollout(u)
            yaw = refs[:, 2]
            cte = (Xs-refs[:,0])*np.sin(yaw)-(Ys-refs[:,1])*np.cos(yaw)
            heading = np.arctan2(np.sin(Ps-heading_refs), np.cos(Ps-heading_refs))
            total = np.sum(self.Q_cte*cte**2+self.Q_psi*heading**2+self.Q_v*(Vs-refs[:,3])**2)
            total += self.Q_cte*cte[-1]**2+self.Q_psi*heading[-1]**2
            total += np.sum(self.R_steer*d_seq**2+self.R_acc*a_seq**2
                     +self.dR_steer*np.diff(np.r_[up0,d_seq])**2
                     +self.dR_acc*np.diff(np.r_[ua0,a_seq])**2)
            for points in slow_pts_list:
                points=np.asarray(points)
                dx=points[:-1,0]-Xs[:-1];dy=points[:-1,1]-Ys[:-1]
                lon=dx*np.cos(Ps[:-1])+dy*np.sin(Ps[:-1])
                lat=dx*np.sin(Ps[:-1])-dy*np.cos(Ps[:-1])
                ell=np.hypot(lon/slR,lat/laR)
                total += self.slow_W*np.sum(np.maximum(1.5-ell,0.)**2)
            return float(total)

        def road_constraint(u):
            Xs, Ys, _, _ = rollout(u)
            yaw=refs[1:,2]
            cte=(Xs[1:]-refs[1:,0])*np.sin(yaw)-(Ys[1:]-refs[1:,1])*np.cos(yaw)
            s_road = u[2*N]
            return np.column_stack((cte-refs[1:,4]+s_road, refs[1:,5]-cte+s_road)).ravel()

        def clearance_constraint(u):
            Xs, Ys, Ps, _ = rollout(u)
            values=[]
            for points in slow_pts_list:
                points=np.asarray(points)
                dx=points[1:,0]-Xs[1:];dy=points[1:,1]-Ys[1:]
                lon=dx*np.cos(Ps[1:])+dy*np.sin(Ps[1:])
                lat=dx*np.sin(Ps[1:])-dy*np.cos(Ps[1:])
                values.extend(np.hypot(lon/slR,lat/laR)-self.hard_ellipse_min+u[2*N+1])
            return np.asarray(values or [1.],dtype=float)

        def release_limit(previous_accel, speed):
            # At low speed release a latched brake to neutral, but do not
            # exempt positive acceleration from the ordinary jerk envelope.
            normal = MAX_JERK*dt
            return np.where((speed < BRAKE_RELEASE_SPEED) & (previous_accel < 0.),
                            np.maximum(normal, -previous_accel), normal)

        def rate_constraint(u):
            d_seq, a_seq = u[:N], u[N:2*N]
            d_prev = np.r_[up0, d_seq[:-1]]
            a_prev = np.r_[ua0, a_seq[:-1]]
            d_change = d_seq-d_prev
            a_change = a_seq-a_prev
            _, _, _, predicted_speed = rollout(u)
            brake_release_limit = release_limit(a_prev, predicted_speed[:-1])
            return np.r_[MAX_STEER_RATE*dt-d_change,
                         MAX_STEER_RATE*dt+d_change,
                         brake_release_limit-a_change,   # a rising: brake off
                         MAX_JERK*dt+a_change]           # a falling: brake on

        def speed_constraint(u):
            _, _, _, speeds = rollout(u)
            # Keep dynamics differentiable: non-negative speed is an explicit
            # constraint rather than max(v + a*dt, 0), whose flat branch can
            # trap SLSQP at standstill after a braking fallback.
            return np.r_[speeds[1:], MAX_PREDICTED_SPEED-speeds[1:]]

        def dynamics_constraint(u):
            _, _, _, speeds = rollout(u)
            lateral = speeds[:-1]**2*np.tan(u[:N])/WHEELBASE
            lat_limit = min(float(self.a_lat_max), MAX_LATERAL_ACCELERATION)
            return np.r_[lat_limit-lateral, lat_limit+lateral,
                         acceleration_limit(speeds[:-1])-u[N:2*N]]

        def project_onto_rate_envelope(u0_raw):
            """Clip a raw initial guess onto the command-rate envelope from
            the current applied command, so SLSQP never starts from a point
            the rate constraints immediately forbid. A runtime override may
            differ from the previously predicted first command; starting
            SLSQP from that stale, infeasible sequence is unreliable."""
            seed = u0_raw.copy()
            seed[:N] = np.clip(seed[:N], -MAX_STEER, MAX_STEER)
            seed[N:2*N] = np.clip(seed[N:2*N], MAX_BRK, MAX_ACC)
            seed[2*N:] = np.clip(seed[2*N:], 0.0, None)
            steer_limit = MAX_STEER_RATE*dt
            accel_limit = MAX_JERK*dt
            steer_prev, accel_prev = up0, ua0
            seed_speed = v0
            for k in range(N):
                seed[k] = np.clip(seed[k], steer_prev-steer_limit,
                                  steer_prev+steer_limit)
                # Same asymmetry as rate_constraint, or the warm start is
                # projected onto a tighter envelope than the constraints and
                # SLSQP starts from a point it is not allowed to improve on.
                seed[N+k] = np.clip(seed[N+k], accel_prev-accel_limit,
                                    accel_prev+float(release_limit(accel_prev, seed_speed)))
                seed_speed += seed[N+k]*dt
                steer_prev, accel_prev = seed[k], seed[N+k]
            return seed

        if self._prev_u is not None and len(self._prev_u) == 2*N+2:
            pd, pa = self._prev_u[:N], self._prev_u[N:2*N]
            # Slacks restart at zero: the warm start assumes the hard
            # constraints can be met and lets the solver prove otherwise.
            u0_primary = np.r_[np.r_[pd[1:], pd[-1]], np.r_[pa[1:], pa[-1]], 0.0, 0.0]
        else:
            u0_primary = np.r_[np.full(N, up0), np.full(N, ua0), 0.0, 0.0]
        u0_primary = project_onto_rate_envelope(u0_primary)

        constraints = [
            {'type': 'ineq', 'fun': road_constraint},
            {'type': 'ineq', 'fun': clearance_constraint},
            {'type': 'ineq', 'fun': rate_constraint},
            {'type': 'ineq', 'fun': speed_constraint},
            {'type': 'ineq', 'fun': dynamics_constraint},
        ]
        bounds = ([(-MAX_STEER, MAX_STEER)]*N + [(MAX_BRK, MAX_ACC)]*N
                  + [(0.0, ROAD_SLACK_MAX), (0.0, float(self.hard_ellipse_min))])

        def attempt(u0):
            # Q_v can make the raw objective O(1e6). SLSQP then takes poor
            # finite-difference steps and returns a nearly feasible rate
            # sequence as a failure. Scaling by the seed cost preserves the
            # minimizer.
            seed_objective = objective(u0)
            if not math.isfinite(seed_objective):
                return None
            scale = max(abs(seed_objective), 1.0)
            with warnings.catch_warnings():
                # SLSQP deliberately clips internal trial/finite-difference
                # points to Bounds. SciPy warns about that operation even
                # when the final candidate is valid; final feasibility is
                # checked explicitly below.
                warnings.filterwarnings(
                    'ignore',
                    message='Values in x were outside bounds during a minimize step.*',
                    category=RuntimeWarning)
                res = minimize(lambda u: objective(u)/scale
                               + SLACK_PENALTY_REL*(u[2*N] + u[2*N+1]),
                               u0, method='SLSQP', bounds=bounds,
                               constraints=constraints,
                               options={'maxiter': 120, 'ftol': 1e-7, 'eps': 1e-5})

            candidate = np.asarray(getattr(res, 'x', u0), dtype=float)
            blocks = (('road',      road_constraint(candidate)),
                      ('clearance', clearance_constraint(candidate)),
                      ('rate',      rate_constraint(candidate)),
                      ('speed',     speed_constraint(candidate)),
                      ('dynamics',  dynamics_constraint(candidate)))
            residuals = np.r_[tuple(b for _, b in blocks)]
            max_violation = max(0.0, -float(np.min(residuals)))
            # Name the binding block. train.py's baseline gate reports only
            # the scalar max_violation, which says a solve was infeasible
            # but not WHICH constraint made it so — road edge, obstacle
            # ellipse, command rate or the speed floor are four very
            # different diagnoses.
            worst_block, worst_value = 'none', 0.0
            for name, values in blocks:
                if len(values):
                    v = max(0.0, -float(np.min(values)))
                    if v > worst_value:
                        worst_block, worst_value = name, v
            ok = (bool(getattr(res, 'success', False))
                  and math.isfinite(float(getattr(res, 'fun', math.inf)))
                  and np.all(np.isfinite(candidate))
                  and max_violation <= 1e-4)
            # How much the hard corridor / clearance had to give: the
            # residual with the slack zeroed. That is the TRUE violation,
            # kept as telemetry while the slacked solve is what gets applied.
            unslacked = candidate.copy(); unslacked[2*N:] = 0.0
            needed = max(0.0, -float(np.min(np.r_[road_constraint(unslacked),
                                                  clearance_constraint(unslacked)])))
            status = {
                'success': ok,
                'solver_success': bool(getattr(res, 'success', False)),
                'status': int(getattr(res, 'status', -1)),
                'message': str(getattr(res, 'message', '')),
                'max_violation': float(max_violation),
                'violated_constraint': worst_block,
                'objective_scale': float(scale),
                'slack_road': float(candidate[2*N]),
                'slack_clearance': float(candidate[2*N+1]),
                'unslacked_violation': float(needed),
            }
            return candidate, ok, max_violation, status

        attempts = []
        primary = attempt(u0_primary)
        if primary is not None:
            attempts.append(primary)

        if not attempts or not attempts[0][1]:
            # SLSQP's own "Positive directional derivative for linesearch"
            # failure (and similar line-search breakdowns) is a known
            # warm-start degeneracy, not proof the true feasible region is
            # far away: live traces showed a handful of consecutive
            # failures exactly where the warm start crossed a sharp
            # steering reversal, while equally sharp turns elsewhere in the
            # same episode solved fine. A second attempt from a genuinely
            # different seed frequently succeeds where the first didn't.
            #
            # The retry seed is derived from the REFERENCE's own heading and
            # terminal speed rather than from whatever command is currently
            # applied, so it is structurally independent of u0_primary (both
            # the shifted-warm-start and the flat-repeat constructions are
            # built from up0/ua0, and would retry identically-and-uselessly
            # against themselves) and specifically informative near a sharp
            # turn, since it already leans toward where the road goes.
            # Sign comes from the model in _step_kinematic/rollout:
            #     psi_next = psi - v/L*tan(delta)*dt
            # so a POSITIVE delta DECREASES psi. Closing a positive heading
            # error (heading_ref above psi) therefore needs a NEGATIVE
            # delta — the same inversion reference_fallback() applies.
            # Inverting the model rather than using a bare proportional gain
            # keeps the seed dimensionally consistent: heading_err/tau is a
            # desired yaw rate, and tan(delta) = -L*psi_dot/v.
            heading_err = np.arctan2(np.sin(heading_refs[:N]-psi0),
                                     np.cos(heading_refs[:N]-psi0))
            tau = max(N*dt, dt)
            geometric_seed = np.r_[
                np.clip(-np.arctan(WHEELBASE*heading_err/(max(v0, 1.0)*tau)),
                        -MAX_STEER, MAX_STEER),
                np.full(N, float(np.clip((refs[-1, 3]-v0)/(N*dt), MAX_BRK, MAX_ACC))),
                np.zeros(2)]
            retry = attempt(project_onto_rate_envelope(geometric_seed))
            if retry is not None:
                attempts.append(retry)

        if not attempts:
            self._prev_u = None
            self.last_status = {
                'success': False, 'solver_success': False, 'status': -2,
                'message': 'non-finite objective at all seeds',
                'max_violation': math.inf, 'objective_scale': 1.0,
                'slack_road': 0.0, 'slack_clearance': 0.0,
                'unslacked_violation': math.inf,
            }
            return np.asarray(u_prev, dtype=float).copy(), math.inf

        # Prefer a successful attempt; if both failed, report whichever
        # candidate came closer to feasible.
        candidate, ok, max_violation, status = min(
            attempts, key=lambda a: (not a[1], a[2]))
        self.last_status = status
        if not ok:
            self._prev_u = None
            return np.asarray(u_prev, dtype=float).copy(), math.inf

        self._prev_u = candidate.copy()
        command = np.array([np.clip(candidate[0], -MAX_STEER, MAX_STEER),
                            np.clip(candidate[N], MAX_BRK, MAX_ACC)])
        return command, float(objective(candidate))

    def description(self):
        return (f'{self.model}-MPC | N={self.N} | Qcte={self.Q_cte:g} '
                f'Qv={self.Q_v:g} | dRsteer={self.dR_steer:g} | '
                f'local-NPC ellipse={self.slow_long_radius:g}x'
                f'{self.slow_lat_radius:g} hard={self.hard_ellipse_min:g}')
