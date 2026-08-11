from __future__ import annotations

import os

import mujoco
import numpy as np
from mujoco import rollout

import prepare

# ===========================================================================
# Tunable controller parameters
# ===========================================================================

PARAMS = {
    "horizon": 80,          # planning horizon [control steps]
    "n_samples": 192,       # MPPI rollouts per control step
    "temperature": 0.5,     # MPPI lambda (softmax temperature)
    "noise_sigma": 1.0,     # exploration std on the (clipped) controls
    "w_angle": 10.0,        # cost weight: pole angle error from upright
    "w_cart": 1.0,          # cost weight: cart position from centre (always on)
    "w_velocity": 0.1,      # cost weight: cart + pole velocities
    "w_control": 0.01,      # cost weight: control effort
    # Near-upright ("catch made, now go home") regulation. These act only when
    # the pole is close to upright, so swing-up pumping stays unpenalized.
    "w_cart_near": 20.0,    # extra cart-position weight, gated on near-upright
    "w_cart_vel_near": 2.0, # cart-velocity damping, gated on near-upright
    "near_width": 0.4,      # rad: gate width, exp(-(angle/near_width)^2)
    # Energy shaping for the swing-up phase, applied only away from upright:
    # penalize the gap between the pole's pendulum energy and the energy it needs
    # to stand up at rest.
    "w_energy": 50.0,
    # LQR stabilizer that takes over once the pole is caught. Its gains are
    # derived from the frozen plant model at construction time, not tuned by hand:
    # lqr_q / lqr_r are the Riccati weights on [cart, angle, cart_vel, pole_vel].
    "lqr_q": (1.0, 50.0, 0.5, 5.0),
    "lqr_r": 0.05,
    # Handover thresholds. Engage is deliberately tight (the linear law cannot
    # catch a fast-rotating pole); exit is loose so MPPI is only recalled if the
    # pole is genuinely lost, not for a small transient.
    "lqr_engage_angle": 0.25,     # rad
    "lqr_engage_pole_vel": 1.0,   # rad/s
    "lqr_exit_angle": 0.50,       # rad
    "lqr_exit_pole_vel": 2.50,    # rad/s
}


def stage_cost(states: np.ndarray, controls: np.ndarray, idx: dict[str, int],
               params: dict) -> np.ndarray:
    """Vectorized rollout cost used to weight the MPPI samples.

    Args:
        states:   (n_samples, T, nstate) full-physics states after each sim step.
        controls: (n_samples, horizon)   the per-control-step controls applied.
        idx:      state-vector index map from `prepare.state_indices`.
        params:   the PARAMS dict.

    Returns:
        (n_samples,) total cost per rollout (lower is better).

    This is the controller's OWN cost.
    """
    angle = prepare.wrap_angle(states[:, :, idx["pole_angle"]])
    cart = states[:, :, idx["cart_pos"]]
    cart_vel = states[:, :, idx["cart_vel"]]
    pole_vel = states[:, :, idx["pole_vel"]]

    # Near-upright gate: ~1 when the pole is caught, ~0 while it is still
    # swinging. Cart regulation rides on this gate so that the pumping phase can
    # use the whole rail while the stabilization phase is pushed back to centre.
    # Because the gate itself vanishes when the pole falls, the cart term can
    # never bribe the controller into dropping the pole to race home.
    near = np.exp(-(angle / params["near_width"]) ** 2)

    # Energy shaping, active only away from upright (the `1 - near` gate). The
    # quadratic angle error tells the planner to be closer to upright, which is a
    # poor description of a swing-up: the pole cannot get there without first
    # acquiring energy, and acquiring it means swinging away from the target.
    # E = 0.5 * I_hinge * pole_vel^2 + m*g*d * cos(angle) is the pendulum energy
    # about the hinge, and E_target = m*g*d is what standing up at rest costs, so
    # this term asks directly for "pump until you have exactly enough".
    i_hinge, mgd = params["_pole_inertia"], params["_pole_mgd"]
    energy_gap = 0.5 * i_hinge * pole_vel**2 + mgd * np.cos(angle) - mgd

    traj = (
        params["w_angle"] * angle**2
        + (params["w_cart"] + params["w_cart_near"] * near) * cart**2
        + params["w_velocity"] * (cart_vel**2 + pole_vel**2)
        + params["w_cart_vel_near"] * near * cart_vel**2
        + params["w_energy"] * (1.0 - near) * energy_gap**2
    ).sum(axis=1)
    effort = params["w_control"] * (controls**2).sum(axis=1)
    return traj + effort


class HybridController:
    """MPPI swing-up handing over to an LQR stabilizer once the pole is caught.

    The two phases of this task want opposite things from a controller. Swinging
    the pole up is a large, non-linear maneuver that needs the whole rail and
    aggressive, exploratory control: sampling MPPI does it reliably. Holding the
    pole inside 0.05 rad while returning the cart to centre is a precision
    regulation problem, and a sampling controller is a poor regulator — its
    applied control carries the sampling noise, which is what keeps shaking the
    pole out of the success band. So MPPI runs until the pole is caught, then a
    linear-quadratic feedback law takes over, with hysteresis back to MPPI if the
    pole is genuinely lost.
    """

    def __init__(self, params: dict):
        self.params = dict(params)
        self.model = prepare.build_model()
        self.nu = self.model.nu
        self.idx = prepare.state_indices(self.model)
        self.nstate = mujoco.mj_stateSize(
            self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS
        )
        self.decimation = prepare.DECIMATION

        # Warm threaded rollout pool (created once, reused across control steps
        # so the measured planning time reflects steady-state compute).
        self.nthread = max(1, min(int(self.params["n_samples"]), os.cpu_count() or 1, 16))
        self._rollout = rollout.Rollout(nthread=self.nthread)
        self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]

        self.rng: np.random.Generator | None = None
        self.U = np.zeros(int(self.params["horizon"]))

        # Pole constants for the energy term, read off the compiled model rather
        # than hardcoded: inertia about the hinge (parallel-axis from the COM
        # inertia) and the m*g*d that sets the energy needed to stand up.
        pole = self.model.body("pole_1").id
        mass = float(self.model.body_mass[pole])
        d = float(np.linalg.norm(self.model.body_ipos[pole]))
        i_com = float(self.model.body_inertia[pole][1])       # about the hinge axis (y)
        g = float(abs(self.model.opt.gravity[2]))
        self.params["_pole_inertia"] = i_com + mass * d * d
        self.params["_pole_mgd"] = mass * g * d

        # Stabilizer gains, derived once from the frozen plant (no runtime cost).
        self.K = self._build_lqr()
        self._lqr_active = False

    # -- LQR stabilizer ----------------------------------------------------

    def _period_map(self, data: mujoco.MjData, x: np.ndarray, u: float) -> np.ndarray:
        """One control period of the true plant: hold `u` for DECIMATION sim steps."""
        mujoco.mj_resetData(self.model, data)
        data.qpos[0], data.qpos[1] = x[0], x[1]
        data.qvel[0], data.qvel[1] = x[2], x[3]
        data.ctrl[0] = u
        mujoco.mj_forward(self.model, data)
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, data)
        return np.array([data.qpos[0], data.qpos[1], data.qvel[0], data.qvel[1]])

    def _build_lqr(self) -> np.ndarray:
        """Discrete LQR gain about the upright fixed point, from the frozen model.

        The dynamics are linearized by central finite differences of the
        control-period map (`mjd_transitionFD` cannot be used here: the frozen
        model integrates with RK4, which it rejects), then the discrete Riccati
        equation is iterated to convergence. Done once in the constructor, so it
        costs nothing against the real-time budget.
        """
        data = mujoco.MjData(self.model)
        nx = 4
        x0 = np.zeros(nx)
        hx = hu = 1e-5

        A = np.empty((nx, nx))
        for j in range(nx):
            e = np.zeros(nx)
            e[j] = hx
            A[:, j] = (self._period_map(data, x0 + e, 0.0)
                       - self._period_map(data, x0 - e, 0.0)) / (2.0 * hx)
        B = ((self._period_map(data, x0, hu)
              - self._period_map(data, x0, -hu)) / (2.0 * hu)).reshape(nx, 1)

        Q = np.diag(np.asarray(self.params["lqr_q"], dtype=float))
        R = np.array([[float(self.params["lqr_r"])]])
        P = Q.copy()
        for _ in range(20000):
            BtP = B.T @ P
            K = np.linalg.solve(R + BtP @ B, BtP @ A)
            P_next = Q + A.T @ P @ (A - B @ K)
            if np.max(np.abs(P_next - P)) < 1e-12:
                P = P_next
                break
            P = P_next
        BtP = B.T @ P
        return np.linalg.solve(R + BtP @ B, BtP @ A)      # (1, 4)

    def _lqr_engaged(self, x: np.ndarray) -> bool:
        """Hysteretic handover: engage on a caught pole, release on a lost one."""
        angle, pole_vel = abs(x[1]), abs(x[3])
        if self._lqr_active:
            if (angle > float(self.params["lqr_exit_angle"])
                    or pole_vel > float(self.params["lqr_exit_pole_vel"])):
                self._lqr_active = False
                # Hand a clean slate back to MPPI: the shelved plan is stale.
                self.U = np.zeros(int(self.params["horizon"]))
        elif (angle <= float(self.params["lqr_engage_angle"])
                and pole_vel <= float(self.params["lqr_engage_pole_vel"])):
            self._lqr_active = True
        return self._lqr_active

    def reset(self, seed: int) -> None:
        """Clear the nominal plan and (re)seed the sampler deterministically."""
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros(int(self.params["horizon"]))
        self._lqr_active = False

    def plan(self, state: np.ndarray) -> float:
        """Return the control to apply now, given the current full-physics state."""
        assert self.rng is not None, "call reset(seed) before plan()"

        x = np.array([
            state[self.idx["cart_pos"]],
            prepare.wrap_angle(state[self.idx["pole_angle"]]),
            state[self.idx["cart_vel"]],
            state[self.idx["pole_vel"]],
        ])
        if self._lqr_engaged(x):
            return float(np.clip(-(self.K @ x)[0], -1.0, 1.0))

        return self._plan_mppi(state)

    def _plan_mppi(self, state: np.ndarray) -> float:
        """The sampling swing-up planner (used until the stabilizer engages)."""
        H = int(self.params["horizon"])
        K = int(self.params["n_samples"])
        D = self.decimation
        sigma = float(self.params["noise_sigma"])
        temperature = float(self.params["temperature"])

        # Sample noisy control sequences around the nominal plan, clip to range.
        eps = self.rng.normal(0.0, sigma, size=(K, H))
        V = np.clip(self.U[None, :] + eps, -1.0, 1.0)          # (K, H)

        # Expand each control over the decimation sub-steps for the rollout.
        control = np.repeat(V, D, axis=1)[:, :, None]          # (K, H*D, 1)
        control = np.ascontiguousarray(control, dtype=np.float64)

        initial_state = np.ascontiguousarray(
            np.broadcast_to(state, (K, self.nstate)), dtype=np.float64
        )

        out_state, _ = self._rollout.rollout(
            self.model, self._datas, initial_state, control=control
        )  # (K, H*D, nstate)

        costs = stage_cost(out_state, V, self.idx, self.params)

        # Path-integral (softmax) weighting; shift by the min for stability.
        beta = costs.min()
        weights = np.exp(-(costs - beta) / max(temperature, 1e-6))
        weights /= weights.sum()

        self.U = self.U + (weights[:, None] * eps).sum(axis=0)  # (H,)
        u0 = float(np.clip(self.U[0], -1.0, 1.0))

        # Receding-horizon warm start: shift the plan, append a zero.
        self.U = np.concatenate([self.U[1:], [0.0]])
        return u0

    def close(self) -> None:
        self._rollout.close()


def build_controller() -> HybridController:
    """Factory used by prepare/train/test to instantiate the controller."""
    return HybridController(PARAMS)
