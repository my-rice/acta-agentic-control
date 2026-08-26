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
    "horizon": 60,          # planning horizon [control steps]
    "n_samples": 768,       # MPPI rollouts per control step
    "temperature": 0.5,     # MPPI lambda: floor on the softmax temperature
    "temp_frac": 0.1,       # softmax temperature as a fraction of the cost spread
    "noise_sigma": 1.0,     # exploration std while far from upright
    "sigma_min": 0.1,       # exploration std once balancing
    "gate_angle": 0.30,     # rad: angle at which the noise is fully wide
    "gate_vel": 1.5,        # rad/s: pole rate at which the noise is fully wide
    "w_angle": 10.0,        # cost weight: pole angle error from upright
    "w_cart": 1.0,          # cost weight: cart position from centre
    "w_velocity": 0.1,      # cost weight: cart + pole velocities
    "w_control": 0.01,      # cost weight: control effort
    "w_energy": 30.0,       # cost weight: pole energy error from the upright orbit
    "w_bound": 60.0,        # cost weight: cart excursion beyond the success bound
    "w_terminal": 25.0,     # multiplier on the final horizon step of the state cost
    "max_threads": 96,      # rollout worker cap (the real-time budget is the limit)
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

    # Normalized pole energy in the cart frame: 0.5*alpha*pole_vel^2 + cos(angle),
    # with alpha = I_hinge / (m*g*l_com) so that the term equals 1 exactly on the
    # upright equilibrium at rest and -1 hanging at rest. Penalising its error
    # gives the swing-up a gradient the angle term does not have: `angle**2` is
    # stationary at the hanging position, so a horizon shorter than half a
    # pendulum period sees almost no reward for starting to pump.
    energy = 0.5 * params["energy_alpha"] * pole_vel**2 + np.cos(angle)

    # One-sided barrier on the cart: free anywhere inside the success box,
    # sharply penalised outside it. The metric charges every step with
    # |cart| > CART_SUCCESS_BOUND exactly as if the pole had fallen, and the
    # measured behaviour is that the pump throws the cart all the way to the
    # rail limit and then has to crawl back, so this is charged directly.
    excess = np.maximum(np.abs(cart) - prepare.CART_SUCCESS_BOUND, 0.0)

    traj = (
        params["w_angle"] * angle**2
        + params["w_cart"] * cart**2
        + params["w_velocity"] * (cart_vel**2 + pole_vel**2)
        + params["w_energy"] * (energy - 1.0) ** 2
        + params["w_bound"] * excess**2
    ).sum(axis=1)
    effort = params["w_control"] * (controls**2).sum(axis=1)

    # Terminal cost. The running cost weights every step of the horizon equally,
    # so a plan that is roughly right throughout scores the same as one that ends
    # precisely on target; charging the final state as if it were `w_terminal`
    # steps makes the planner care where the horizon actually lands.
    terminal = params["w_terminal"] * (
        params["w_angle"] * angle[:, -1] ** 2
        + params["w_cart"] * cart[:, -1] ** 2
        + params["w_velocity"] * (cart_vel[:, -1] ** 2 + pole_vel[:, -1] ** 2)
    )
    return traj + effort + terminal


class MPPIController:
    """Model Predictive Path Integral controller over the frozen plant model."""

    def __init__(self, params: dict):
        self.params = dict(params)
        self.model = prepare.build_model()
        self.nu = self.model.nu
        self.idx = prepare.state_indices(self.model)
        self.nstate = mujoco.mj_stateSize(
            self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS
        )
        self.decimation = prepare.DECIMATION
        self.params["energy_alpha"] = self._energy_alpha()

        # Warm threaded rollout pool (created once, reused across control steps
        # so the measured planning time reflects steady-state compute).
        self.nthread = max(1, min(int(self.params["n_samples"]),
                                  os.cpu_count() or 1,
                                  int(self.params["max_threads"])))
        self._rollout = rollout.Rollout(nthread=self.nthread)
        self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]

        self.rng: np.random.Generator | None = None
        self.U = np.zeros(int(self.params["horizon"]))

    def _energy_alpha(self) -> float:
        """I_hinge / (m * g * l_com) for the pole, read off the compiled model."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pole_1")
        mass = float(self.model.body_mass[bid])
        l_com = float(abs(self.model.body_ipos[bid][2]))
        # Transverse inertia about the hinge axis; the axial term is negligible
        # for a slender capsule, so the largest diagonal entry is the right one.
        inertia_hinge = float(max(self.model.body_inertia[bid])) + mass * l_com**2
        gravity = float(abs(self.model.opt.gravity[2]))
        return inertia_hinge / (mass * gravity * l_com)

    def reset(self, seed: int) -> None:
        """Clear the nominal plan and (re)seed the sampler deterministically."""
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros(int(self.params["horizon"]))

    def plan(self, state: np.ndarray) -> float:
        """Return the control to apply now, given the current full-physics state."""
        assert self.rng is not None, "call reset(seed) before plan()"
        H = int(self.params["horizon"])
        K = int(self.params["n_samples"])
        D = self.decimation
        # State-dependent exploration. Balancing needs corrections of order
        # 0.05, so a fixed sigma of 1.0 buries the useful signal under noise
        # twenty times its size and the plan cannot resolve a fine trim; the
        # swing-up, in contrast, needs the wide noise to find a pump at all.
        # The gate is 1 far from upright and 0 once the pole is up and slow.
        angle_now = abs(float(prepare.wrap_angle(state[self.idx["pole_angle"]])))
        rate_now = abs(float(state[self.idx["pole_vel"]]))
        gate = min(1.0, max(angle_now / float(self.params["gate_angle"]),
                            rate_now / float(self.params["gate_vel"])))
        sigma_min = float(self.params["sigma_min"])
        sigma = sigma_min + (float(self.params["noise_sigma"]) - sigma_min) * gate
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
        # The temperature is set from the spread of this step's own costs. A
        # fixed lambda cannot serve both regimes: the costs span ~4000 during
        # swing-up and ~80 at the hold, so lambda=0.5 gave a measured effective
        # sample size of 1.0 out of 768 while pumping -- the controller was
        # paying for 768 rollouts and using one, i.e. best-of-N shooting rather
        # than a path integral. Scaling with the spread keeps the weighting
        # informative in both regimes.
        beta = costs.min()
        temperature = max(temperature,
                          float(self.params["temp_frac"]) * (costs.mean() - beta))
        weights = np.exp(-(costs - beta) / max(temperature, 1e-6))
        weights /= weights.sum()

        # Keep the nominal plan inside the actuator range. Without this the
        # weighted update accumulates unboundedly (measured |U| up to ~12 on a
        # [-1, 1] actuator), which saturates every sample through the clip in
        # `V` and degenerates MPPI into a bang-bang policy with no exploration.
        self.U = np.clip(self.U + (weights[:, None] * eps).sum(axis=0), -1.0, 1.0)
        u0 = float(self.U[0])

        # Receding-horizon warm start: shift the plan, append a zero.
        self.U = np.concatenate([self.U[1:], [0.0]])
        return u0

    def close(self) -> None:
        self._rollout.close()


def build_controller() -> MPPIController:
    """Factory used by prepare/train/test to instantiate the controller."""
    return MPPIController(PARAMS)
