# Cartpole Swing-Up + Stabilization Benchmark

## 1. System Description

The benchmark is a cart-pole performing a swing-up and
stabilization task in the MuJoCo simulator:

- **Plant**: a cart on a horizontal rail with a single un-actuated pole hinged on
  top with one actuator, a force motor on the cart. The pole is
  driven only indirectly, by moving the cart.
- **State**: `[cart_position, pole_angle, cart_velocity, pole_angular_velocity]`. The cart position spans [-1.8, 1.8] m, the pole angle spans [-π, π] rad (0 = upright), and the velocities are unbounded.
- **Task**: each episode starts with the pole hanging down (`pole_angle = π + eps`, where `eps` is a small perturbation) and the cart near centre, at rest. The controller must swing the pole up and then stabilize it upright (`pole_angle = 0`), keeping the cart near centre (`cart_position = 0`).

- **Inputs**: a single scalar cart force command in `[-1, 1]` (`ctrlrange = [-1, 1]`, `gear = 10`), applied
  at 50 Hz.
- **Output being scored**: the pole angle and cart position over the final 2 s.

## 2. Physical Setup

- Simulation timestep `0.01 s` with contacts disabled.
- Control decimation `2`.
- Episode length 10 s (500 control steps).

## 3. Controller

The controller is an MPPI (Model Predictive Path Integral).
Each control step it samples many noisy control sequences over a finite horizon,
rolls them out through the plant model with `mujoco.rollout`, scores each rollout
with a quadratic cost, and combines them with a softmax (path-integral) weighting
to update its nominal plan; it applies the first control and recedes the horizon.

The agent can modify the `PARAMS` dict and the cost form. In particular, it can change:

- `horizon`: planning horizon (control quality vs. planning cost)
- `n_samples`: MPPI rollouts per step (control quality vs. planning cost)
- `temperature`: softmax sharpness
- `noise_sigma`: exploration std
- `w_angle`, `w_cart`, `w_velocity`, `w_control`: cost weights
- `stage_cost`: the functional form of the cost itself

## 4. Evaluation

The metric is the `success_rate`, that is the fraction of initial conditions (ICs) for which the pole holds within the range [-0.05, 0.05] rad of upright **and** the cart within [-0.5, 0.5] m of centre at every step of the final 2 s.

In addition, a config counts only if its mean per-step planning time fits inside the `20 ms` control period, and anything slower is discarded before ranking. Ties are broken by two secondary metrics, both minimized: `mean_cost` (integrated quadratic cost) and `mean_time_to_upright` (seconds until the pole settles upright for good).

The metric reads pole angle and cart position straight off the simulator state under fixed seeds (initial condition and per-IC sampler), so it is deterministic and independent of the controller's own cost weights. Only `plan_time` carries wall-clock noise. Keep/discard decisions run on a validation batch (`IC_SEED`, 20 ICs), while a held-out batch (`TEST_IC_SEED`, 40 ICs) is reserved for final reporting.
