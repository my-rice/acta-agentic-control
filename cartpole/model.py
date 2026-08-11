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
    "horizon": 40,          # planning horizon [control steps]
    "n_samples": 256,       # MPPI rollouts per control step
    "temperature": 0.5,     # MPPI lambda (softmax temperature)
    "noise_sigma": 1.0,     # exploration std on the (clipped) controls
    "noise_beta": 0.7,      # AR(1) time-correlation of the sampled noise (0 = white)
    "w_angle": 10.0,        # cost weight: pole angle error from upright
    "w_cart": 1.0,          # cost weight: cart position from centre (always on)
    "w_velocity": 0.1,      # cost weight: cart + pole velocities
    "w_control": 0.01,      # cost weight: control effort
    # Near-upright ("catch made, now go home") regulation. These act only when
    # the pole is close to upright, so swing-up pumping stays unpenalized.
    "w_cart_near": 20.0,    # extra cart-position weight, gated on near-upright
    "w_cart_vel_near": 2.0, # cart-velocity damping, gated on near-upright
    "near_width": 0.4,      # rad: gate width, exp(-(angle/near_width)^2)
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

    traj = (
        params["w_angle"] * angle**2
        + (params["w_cart"] + params["w_cart_near"] * near) * cart**2
        + params["w_velocity"] * (cart_vel**2 + pole_vel**2)
        + params["w_cart_vel_near"] * near * cart_vel**2
    ).sum(axis=1)
    effort = params["w_control"] * (controls**2).sum(axis=1)
    return traj + effort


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

        # Warm threaded rollout pool (created once, reused across control steps
        # so the measured planning time reflects steady-state compute).
        self.nthread = max(1, min(int(self.params["n_samples"]), os.cpu_count() or 1, 16))
        self._rollout = rollout.Rollout(nthread=self.nthread)
        self._datas = [mujoco.MjData(self.model) for _ in range(self.nthread)]

        self.rng: np.random.Generator | None = None
        self.U = np.zeros(int(self.params["horizon"]))

    def reset(self, seed: int) -> None:
        """Clear the nominal plan and (re)seed the sampler deterministically."""
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros(int(self.params["horizon"]))

    def _correlated_noise(self, K: int, H: int, sigma: float) -> np.ndarray:
        """(K, H) AR(1)-smoothed exploration noise with per-step std `sigma`.

        e[t] = beta * e[t-1] + sqrt(1 - beta^2) * w[t],  w ~ N(0, sigma^2),
        so the marginal std stays `sigma` regardless of the correlation `beta`
        and only the temporal smoothness changes.
        """
        beta = float(self.params["noise_beta"])
        w = self.rng.normal(0.0, sigma, size=(K, H))
        if beta <= 0.0:
            return w
        eps = np.empty_like(w)
        eps[:, 0] = w[:, 0]
        mix = np.sqrt(1.0 - beta * beta)
        for t in range(1, H):
            eps[:, t] = beta * eps[:, t - 1] + mix * w[:, t]
        return eps

    def plan(self, state: np.ndarray) -> float:
        """Return the control to apply now, given the current full-physics state."""
        assert self.rng is not None, "call reset(seed) before plan()"
        H = int(self.params["horizon"])
        K = int(self.params["n_samples"])
        D = self.decimation
        sigma = float(self.params["noise_sigma"])
        temperature = float(self.params["temperature"])

        # Sample noisy control sequences around the nominal plan, clip to range.
        # The noise is time-correlated (AR(1) along the horizon, unit-variance
        # normalized) rather than white. White noise makes every sampled sequence
        # jitter at the control rate, so the greedy pick applies a fresh Gaussian
        # draw each step and the cart chatters, which is what shakes the pole out
        # of the 0.05 rad band. Smoothing the samples keeps the update's full step
        # size — the one property the averaging experiments destroyed — while the
        # sequences on offer are ones the plant can actually track.
        eps = self._correlated_noise(K, H, sigma)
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


def build_controller() -> MPPIController:
    """Factory used by prepare/train/test to instantiate the controller."""
    return MPPIController(PARAMS)
