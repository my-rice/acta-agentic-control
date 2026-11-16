"""
Differentiable rollout engine. Defines the JAX lax.scan loop that advances MJX
physics, applies the REN controller, maps policy controls to actuators, and
turns JSON cost terms into rollout-time scalar costs. Pure loss primitives live
in jax_loss_functions.py.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from mujoco import mjx

from src.jax_loss_functions import (
    f_loss_ca,
    f_loss_box_obst,
    f_loss_obst,
    f_loss_side,
    f_loss_states,
    f_loss_u,
    state_error_with_quaternions,
)

Omega = tuple[jax.Array, jax.Array]
RolloutCarry = tuple[Any, Any, jax.Array, Omega]


class LossContext(eqx.Module):
    """Static/dynamic task information consumed by generic losses."""

    n: int = eqx.field(static=True)
    n_agents: int = eqx.field(static=True)
    xbar: jax.Array

    dof_per_entity: int = eqx.field(static=True)
    qpos_dim_per_entity: int = eqx.field(static=True)
    qvel_dim_per_entity: int = eqx.field(static=True)
    entity_state_dim: int = eqx.field(static=True)
    controls_per_entity: int = eqx.field(static=True)
    position_indices: tuple[int, ...] = eqx.field(static=True)
    quaternion_indices_per_entity: tuple[tuple[int, int, int, int], ...] = eqx.field(static=True)

    agent_radius: float = eqx.field(static=True)
    collision_security_margin: float = eqx.field(static=True)
    bounds: tuple[float, ...] | None = eqx.field(static=True)
    obstacles: tuple[Any, ...] = eqx.field(static=True)
    box_obstacles: tuple[Any, ...] = eqx.field(static=True)
    obstacle_threshold_per_agent: float = eqx.field(static=True)

    pre_stab_mode: str = eqx.field(static=True)


class RolloutConfig(eqx.Module):
    loss_context: LossContext
    qpos_idx: jax.Array
    qvel_idx: jax.Array
    ctrl_low: jax.Array
    ctrl_high: jax.Array
    actuator_ctrl_low: jax.Array
    actuator_ctrl_high: jax.Array
    dof_per_entity: int = eqx.field(static=True)
    control_center: jax.Array | None
    control_interface_type: str = eqx.field(static=True)
    control_interface_params: tuple[tuple[str, Any], ...] = eqx.field(static=True)
    qpos_dim_per_entity: int = eqx.field(static=True)
    qvel_dim_per_entity: int = eqx.field(static=True)

    alpha_terminal: float = eqx.field(static=True)
    pre_stab_K: float = eqx.field(static=True)

    controller_input_clip: float = eqx.field(static=True)

    control_squash: bool = eqx.field(static=True)
    control_clip: bool = eqx.field(static=True)
    control_margin: float = eqx.field(static=True)

    Q: jax.Array | None

    cost_terms: tuple[Any, ...] = eqx.field(static=True)
    controller_inputs: tuple[Any, ...] = eqx.field(static=True)
    task_reference_names: tuple[str, ...] = eqx.field(static=True)
    task_reference_values: tuple[jax.Array, ...]


def state_to_qpos_qvel(
    x: jax.Array,
    *,
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Convert flat per-agent state to MuJoCo qpos/qvel."""
    x = jnp.asarray(x)
    qpos_dim = int(dof_per_entity if qpos_dim_per_entity is None else qpos_dim_per_entity)
    qvel_dim = int(dof_per_entity if qvel_dim_per_entity is None else qvel_dim_per_entity)
    entity_state_dim = qpos_dim + qvel_dim
    x_by_entity = jnp.reshape(x, (-1, entity_state_dim))
    qpos = jnp.reshape(x_by_entity[:, :qpos_dim], (-1,))
    qvel = jnp.reshape(x_by_entity[:, qpos_dim:], (-1,))
    return qpos, qvel


def extract_flat_state(
    data: Any,
    qpos_idx: jax.Array,
    qvel_idx: jax.Array,
    *,
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
) -> jax.Array:
    """Extract flat per-agent state from MuJoCo qpos/qvel."""
    qpos_dim = int(dof_per_entity if qpos_dim_per_entity is None else qpos_dim_per_entity)
    qvel_dim = int(dof_per_entity if qvel_dim_per_entity is None else qvel_dim_per_entity)
    qpos = jnp.take(data.qpos, qpos_idx, axis=0)
    qvel = jnp.take(data.qvel, qvel_idx, axis=0)

    qpos_by_entity = jnp.reshape(qpos, (-1, qpos_dim))
    qvel_by_entity = jnp.reshape(qvel, (-1, qvel_dim))
    x = jnp.concatenate((qpos_by_entity, qvel_by_entity), axis=-1)
    return jnp.reshape(x, (-1,))


def data_with_state(
    data: Any,
    x: jax.Array,
    ctrl: jax.Array,
    *,
    dof_per_entity: int,
    qpos_dim_per_entity: int | None = None,
    qvel_dim_per_entity: int | None = None,
) -> Any:
    """Return MJX data with qpos, qvel, and ctrl replaced from flat arrays."""
    qpos, qvel = state_to_qpos_qvel(
        x,
        dof_per_entity=dof_per_entity,
        qpos_dim_per_entity=qpos_dim_per_entity,
        qvel_dim_per_entity=qvel_dim_per_entity,
    )
    ctrl = jnp.asarray(ctrl, dtype=data.ctrl.dtype)
    return data.replace(
        qpos=jnp.asarray(qpos, dtype=data.qpos.dtype),
        qvel=jnp.asarray(qvel, dtype=data.qvel.dtype),
        ctrl=ctrl,
    )


def _params(spec: Any) -> dict[str, Any]:
    value = getattr(spec, "params", None)
    return {} if value is None else dict(value)


def _term_weight(spec: Any) -> float:
    return float(getattr(spec, "weight", 1.0))


def _term_where(spec: Any) -> str:
    return str(getattr(spec, "where", "running"))


def _applies(spec: Any, phase: str) -> bool:
    where = _term_where(spec)
    return where == phase or where == "both"


def _reference(
    config: RolloutConfig,
    name: str,
    dtype,
) -> jax.Array:
    if name == "xbar":
        return jnp.asarray(config.loss_context.xbar, dtype=dtype)
    for ref_name, value in zip(config.task_reference_names, config.task_reference_values):
        if ref_name == name:
            return jnp.asarray(value, dtype=dtype)
    raise ValueError(f"Task reference {name!r} was not resolved.")


def _target_array(
    config: RolloutConfig,
    target_name: str,
    dtype,
) -> jax.Array:
    return _reference(config, target_name, dtype)


def _wrap_angle_error(err: jax.Array) -> jax.Array:
    return jnp.arctan2(jnp.sin(err), jnp.cos(err))


def _state_error(
    x: jax.Array,
    target: jax.Array,
    *,
    sys: Any | None = None,
    angular_indices: Any = None,
    zero_indices: Any = None,
) -> jax.Array:
    """Compute state error with optional angle wrapping and ignored indices."""
    err = state_error_with_quaternions(x, target, sys)
    if angular_indices is not None:
        idx = jnp.asarray(angular_indices, dtype=jnp.int32)
        err = err.at[idx].set(_wrap_angle_error(jnp.take(err, idx, axis=0)))
    if zero_indices is not None:
        idx = jnp.asarray(zero_indices, dtype=jnp.int32)
        err = err.at[idx].set(jnp.zeros((idx.shape[0],), dtype=err.dtype))
    return err


def _cost_term_value(
    spec: Any,
    t: jax.Array,
    x: jax.Array,
    u: jax.Array,
    config: RolloutConfig,
) -> jax.Array:
    """Evaluate one JSON-configured cost term."""
    term_type = str(getattr(spec, "type"))
    params = _params(spec)

    if term_type == "state_l2":
        target = _target_array(
            config,
            str(params.get("target", "xbar")),
            x.dtype,
        )
        q = (
            jnp.asarray(config.Q, dtype=x.dtype)
            if bool(params.get("use_Q", True)) and config.Q is not None
            else jnp.eye(x.shape[0], dtype=x.dtype)
        )
        dx = _state_error(
            x,
            target,
            sys=config.loss_context,
            angular_indices=params.get("angular_indices"),
            zero_indices=params.get("zero_indices"),
        )
        if params.get("indices") is not None:
            idx = jnp.asarray(params["indices"], dtype=jnp.int32)
            dx_idx = jnp.take(dx, idx, axis=0)
            if bool(params.get("use_Q", True)) and config.Q is not None:
                weights = jnp.take(jnp.diag(q), idx, axis=0)
                return jnp.sum(weights * dx_idx**2)
            return jnp.sum(dx_idx**2)
        return jnp.sum((q @ dx) * dx)

    if term_type == "state_bounds":
        indices = params.get("indices")
        values = x if indices is None else jnp.take(x, jnp.asarray(indices, dtype=jnp.int32), axis=0)
        low = params.get("low")
        high = params.get("high")
        margin = jnp.asarray(float(params.get("margin", 0.0)), dtype=x.dtype)
        total = jnp.zeros((), dtype=x.dtype)
        if low is not None:
            low_arr = jnp.asarray(low, dtype=x.dtype)
            total = total + jnp.sum(jax.nn.relu((low_arr + margin) - values) ** 2)
        if high is not None:
            high_arr = jnp.asarray(high, dtype=x.dtype)
            total = total + jnp.sum(jax.nn.relu(values - (high_arr - margin)) ** 2)
        return total

    if term_type == "control_l2":
        return f_loss_u(t, u)

    if term_type == "pairwise_distance_barrier":
        return f_loss_ca(x, config.loss_context, float(params["min_dist"]))

    if term_type == "ellipsoid_obstacle":
        return f_loss_obst(x, sys=config.loss_context)

    if term_type == "box_obstacle":
        return f_loss_box_obst(x, sys=config.loss_context)

    if term_type == "box_bounds":
        return f_loss_side(x, sys=config.loss_context)

    raise ValueError(f"Unknown cost term type={term_type!r}.")


def _generic_loss(
    phase: str,
    t: jax.Array,
    x: jax.Array,
    u: jax.Array,
    config: RolloutConfig,
) -> jax.Array:
    total = jnp.zeros((), dtype=x.dtype)
    for term in config.cost_terms:
        if _applies(term, phase):
            total = total + _term_weight(term) * _cost_term_value(
                term,
                t,
                x,
                u,
                config,
            )
    return total


def step_loss(
    t: jax.Array,
    x: jax.Array,
    u: jax.Array,
    config: RolloutConfig,
) -> jax.Array:
    return _generic_loss("running", t, x, u, config)


def terminal_loss(
    t_end: int,
    x_final: jax.Array,
    config: RolloutConfig,
) -> jax.Array:
    sys = config.loss_context
    total = jnp.zeros((), dtype=x_final.dtype)
    u_dummy = jnp.zeros_like(config.ctrl_low, dtype=x_final.dtype)
    total = total + _generic_loss(
        "terminal",
        jnp.asarray(t_end),
        x_final,
        u_dummy,
        config,
    )
    if config.alpha_terminal != 0.0:
        total = total + config.alpha_terminal * f_loss_states(jnp.asarray(t_end), x_final, sys, config.Q)
    return total


def pre_stabilizing_control(x: jax.Array, config: RolloutConfig) -> jax.Array:
    """Optional task-configured pre-stabilizer.

    Modes:
      - none: no pre-stabilization

      - quadrotor_position: simple quadrotor outer-loop baseline; writes small
        thrust/roll/pitch/yaw-rate commands in the policy space:
        [collective_thrust, roll_cmd, pitch_cmd, yaw_rate_cmd].
    """
    sys = config.loss_context
    n_ctrl = sys.n_agents * sys.controls_per_entity

    if config.pre_stab_K == 0.0 or sys.pre_stab_mode == "none":
        return jnp.zeros((n_ctrl,), dtype=x.dtype)

    xbar = jnp.asarray(sys.xbar, dtype=x.dtype)
    x_by_entity = jnp.reshape(x, (sys.n_agents, sys.entity_state_dim))
    xbar_by_entity = jnp.reshape(xbar, (sys.n_agents, sys.entity_state_dim))

    if sys.pre_stab_mode == "quadrotor_position":
        if sys.controls_per_entity != 4:
            raise ValueError("quadrotor_position pre-stabilizer expects 4 policy controls per drone.")

        params = _control_interface_params(config)

        pos = x_by_entity[:, 0:3]
        goal = xbar_by_entity[:, 0:3]
        quat = x_by_entity[:, 3:7]
        vel = x_by_entity[:, 7:10]

        e = goal - pos

        kp_xy = jnp.asarray(float(params["pre_stab_kp_xy"]), dtype=x.dtype)
        kd_xy = jnp.asarray(float(params["pre_stab_kd_xy"]), dtype=x.dtype)
        kp_z = jnp.asarray(float(params["pre_stab_kp_z"]), dtype=x.dtype)
        kd_z = jnp.asarray(float(params["pre_stab_kd_z"]), dtype=x.dtype)
        kp_yaw = jnp.asarray(float(params["pre_stab_kp_yaw"]), dtype=x.dtype)

        max_tilt = jnp.asarray(float(params["pre_stab_max_tilt"]), dtype=x.dtype)
        max_thrust_delta = jnp.asarray(float(params["pre_stab_max_thrust_delta"]), dtype=x.dtype)
        max_yaw_rate = jnp.asarray(float(params["pre_stab_max_yaw_rate"]), dtype=x.dtype)

        collective_delta = kp_z * e[:, 2] - kd_z * vel[:, 2]
        collective_delta = jnp.clip(collective_delta, -max_thrust_delta, max_thrust_delta)

        ax = kp_xy * e[:, 0] - kd_xy * vel[:, 0]
        ay = kp_xy * e[:, 1] - kd_xy * vel[:, 1]
        psi = jax.vmap(_quat_to_yaw)(quat)
        cpsi = jnp.cos(psi)
        spsi = jnp.sin(psi)
        pitch_cmd = cpsi * ax + spsi * ay
        roll_cmd = -(-spsi * ax + cpsi * ay)

        roll_cmd = jnp.clip(roll_cmd, -max_tilt, max_tilt)
        pitch_cmd = jnp.clip(pitch_cmd, -max_tilt, max_tilt)

        psi_ref = jax.vmap(_quat_to_yaw)(xbar_by_entity[:, 3:7])
        yaw_err = jnp.arctan2(jnp.sin(psi_ref - psi), jnp.cos(psi_ref - psi))
        yaw_rate_cmd = jnp.clip(kp_yaw * yaw_err, -max_yaw_rate, max_yaw_rate)

        u_by_entity = jnp.stack(
            [collective_delta, roll_cmd, pitch_cmd, yaw_rate_cmd],
            axis=-1,
        )
        return jnp.reshape(u_by_entity, (-1,))

    raise ValueError(f"Unknown pre_stab_mode '{sys.pre_stab_mode}'.")


def controller_feedback_signal(
    x_real: jax.Array,
    x_prediction: jax.Array,
    config: RolloutConfig,
) -> jax.Array:
    """Build the clipped REN input from JSON-configured signal blocks."""
    if config.controller_inputs:
        parts = []
        for block in config.controller_inputs:
            block_type = str(getattr(block, "type"))
            params = _params(block)
            scale = jnp.asarray(float(getattr(block, "scale", 1.0)), dtype=x_real.dtype)
            if block_type == "state":
                value = x_real
            elif block_type == "state_error":
                target = _target_array(config, str(params.get("target", "xbar")), x_real.dtype)
                sign = str(params.get("sign", "current_minus_target"))
                value = _state_error(
                    x_real,
                    target,
                    sys=config.loss_context,
                    angular_indices=params.get("angular_indices"),
                    zero_indices=params.get("zero_indices"),
                )
                if sign != "current_minus_target":
                    value = -value
            elif block_type == "imc_residual":
                value = x_real - x_prediction
            else:
                raise ValueError(f"Unknown controller input block={block_type!r}.")
            value = scale * value
            block_clip = getattr(block, "clip", None)
            if block_clip is not None:
                clip_value = jnp.asarray(float(block_clip), dtype=value.dtype)
                value = jnp.clip(value, -clip_value, clip_value)
            parts.append(value)
        w = jnp.concatenate(parts) if parts else jnp.zeros_like(x_real)
        clip = jnp.asarray(config.controller_input_clip, dtype=x_real.dtype)
        return jnp.clip(w, -clip, clip)

    raise ValueError("controller_inputs must be defined in the system JSON task config.")

def squash_or_clip_control(u_raw: jax.Array, config: RolloutConfig) -> jax.Array:
    """Keep controls in actuator ranges with useful gradients inside the range."""
    if not config.control_squash:
        if not config.control_clip:
            return u_raw
        return jnp.clip(u_raw, config.ctrl_low, config.ctrl_high)

    low = jnp.asarray(config.ctrl_low, dtype=u_raw.dtype)
    high = jnp.asarray(config.ctrl_high, dtype=u_raw.dtype)
    margin = jnp.asarray(config.control_margin, dtype=u_raw.dtype)

    if config.control_center is None:
        center = 0.5 * (low + high)
    else:
        center = jnp.asarray(config.control_center, dtype=u_raw.dtype)

    up = (high - center) * (1.0 - margin)
    dn = (center - low) * (1.0 - margin)
    d = u_raw - center

    up_safe = jnp.where(up > 0.0, up, 1.0)
    dn_safe = jnp.where(dn > 0.0, dn, 1.0)
    squashed = center + jnp.where(
        d >= 0.0,
        up * jnp.tanh(d / up_safe),
        dn * jnp.tanh(d / dn_safe),
    )

    finite = jnp.isfinite(low) & jnp.isfinite(high) & (up > 0.0) & (dn > 0.0)
    return jnp.where(finite, squashed, jnp.clip(u_raw, low, high))


def _control_interface_params(config: RolloutConfig) -> dict[str, Any]:
    return dict(config.control_interface_params)


def _quat_to_roll_pitch(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1.0e-8, dtype=q.dtype))
    qw, qx, qy, qz = q
    roll = jnp.arctan2(
        2.0 * (qw * qx + qy * qz),
        1.0 - 2.0 * (qx * qx + qy * qy),
    )
    pitch_sin = jnp.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = jnp.arcsin(pitch_sin)
    return roll, pitch


def _quat_to_yaw(q: jax.Array) -> jax.Array:
    """Yaw (rotation about world z) from a quaternion, same ZYX family as _quat_to_roll_pitch."""
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1.0e-8, dtype=q.dtype))
    qw, qx, qy, qz = q
    return jnp.arctan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )


def _quadrotor_policy_to_rotors(x: jax.Array, u_policy: jax.Array, config: RolloutConfig) -> jax.Array:
    """Map quadrotor attitude commands to rotor thrusts."""
    sys = config.loss_context
    params = _control_interface_params(config)
    x_by_entity = jnp.reshape(x, (sys.n_agents, sys.entity_state_dim))
    u_by_entity = jnp.reshape(u_policy, (sys.n_agents, sys.controls_per_entity))

    quat_indices = tuple(params["quaternion_indices"])
    omega_indices = tuple(params["omega_indices"])
    arm = jnp.asarray(float(params["arm_length"]), dtype=x.dtype)
    yaw_coeff = jnp.asarray(float(params["yaw_reaction_coeff"]), dtype=x.dtype)
    roll_kp = jnp.asarray(float(params["roll_kp"]), dtype=x.dtype)
    roll_kd = jnp.asarray(float(params["roll_kd"]), dtype=x.dtype)
    pitch_kp = jnp.asarray(float(params["pitch_kp"]), dtype=x.dtype)
    pitch_kd = jnp.asarray(float(params["pitch_kd"]), dtype=x.dtype)
    yaw_rate_kp = jnp.asarray(float(params["yaw_rate_kp"]), dtype=x.dtype)
    rotor_min = jnp.asarray(float(params["rotor_min"]), dtype=x.dtype)
    rotor_max = jnp.asarray(float(params["rotor_max"]), dtype=x.dtype)

    q_idx = jnp.asarray(quat_indices, dtype=jnp.int32)
    w_idx = jnp.asarray(omega_indices, dtype=jnp.int32)
    quat = jnp.take(x_by_entity, q_idx, axis=-1)
    omega = jnp.take(x_by_entity, w_idx, axis=-1)
    roll, pitch = jax.vmap(_quat_to_roll_pitch)(quat)

    collective = u_by_entity[:, 0]
    roll_cmd = u_by_entity[:, 1]
    pitch_cmd = u_by_entity[:, 2]
    yaw_rate_cmd = u_by_entity[:, 3]

    tau_x = roll_kp * (roll_cmd - roll) - roll_kd * omega[:, 0]
    tau_y = pitch_kp * (pitch_cmd - pitch) - pitch_kd * omega[:, 1]
    tau_z = yaw_rate_kp * (yaw_rate_cmd - omega[:, 2])

    arm_safe = jnp.maximum(arm, 1.0e-6)
    yaw_safe = jnp.maximum(yaw_coeff, 1.0e-6)
    fl = 0.25 * collective + tau_x / (4.0 * arm_safe) + tau_y / (4.0 * arm_safe) + tau_z / (4.0 * yaw_safe)
    fr = 0.25 * collective + tau_x / (4.0 * arm_safe) - tau_y / (4.0 * arm_safe) - tau_z / (4.0 * yaw_safe)
    rr = 0.25 * collective - tau_x / (4.0 * arm_safe) - tau_y / (4.0 * arm_safe) + tau_z / (4.0 * yaw_safe)
    rl = 0.25 * collective - tau_x / (4.0 * arm_safe) + tau_y / (4.0 * arm_safe) - tau_z / (4.0 * yaw_safe)
    rotors = jnp.stack([fl, fr, rr, rl], axis=-1)
    return jnp.reshape(jnp.clip(rotors, rotor_min, rotor_max), (-1,))


def policy_to_actuator_control(x: jax.Array, u_policy: jax.Array, config: RolloutConfig) -> jax.Array:
    """Map policy controls to actuator controls and clip to actuator bounds."""
    interface = config.control_interface_type
    if interface == "direct_actuator":
        u_actuator = u_policy
    elif interface == "quadrotor_attitude_mixer":
        u_actuator = _quadrotor_policy_to_rotors(x, u_policy, config)
    else:
        raise ValueError(f"Unknown control_interface_type={interface!r}.")
    return jnp.clip(
        u_actuator,
        jnp.asarray(config.actuator_ctrl_low, dtype=u_actuator.dtype),
        jnp.asarray(config.actuator_ctrl_high, dtype=u_actuator.dtype),
    )


def _extract_final_state(carry: RolloutCarry, config: RolloutConfig) -> jax.Array:
    data_real, _, _, _ = carry
    return extract_flat_state(
        data_real,
        config.qpos_idx,
        config.qvel_idx,
        dof_per_entity=config.dof_per_entity,
        qpos_dim_per_entity=config.qpos_dim_per_entity,
        qvel_dim_per_entity=config.qvel_dim_per_entity,
    )


def _controller_step(controller_params: Any, t: jax.Array, w_hat: jax.Array, xi: jax.Array) -> tuple[jax.Array, jax.Array]:
    return controller_params.step_from_signal(t, w_hat, xi)


def _apply_qvel_disturbance(
    data: Any,
    t: jax.Array,
    qvel_disturbances: jax.Array | None,
) -> Any:
    """Apply the sampled qvel disturbance for the current rollout step."""
    if qvel_disturbances is None:
        return data
    disturbance_t = jnp.asarray(qvel_disturbances[t], dtype=data.qvel.dtype)
    return data.replace(qvel=data.qvel + disturbance_t)


def _scan_step(
    controller_params: Any,
    mjx_model: mjx.Model,
    config: RolloutConfig,
    carry: RolloutCarry,
    t: jax.Array,
    qvel_disturbances: jax.Array | None = None,
) -> tuple[RolloutCarry, dict[str, jax.Array]]:
    """Advance one MJX step and collect rollout diagnostics."""
    data_real, data_prediction, xi, omega = carry

    data_real = _apply_qvel_disturbance(data_real, t, qvel_disturbances)

    x_real = extract_flat_state(
        data_real,
        config.qpos_idx,
        config.qvel_idx,
        dof_per_entity=config.dof_per_entity,
        qpos_dim_per_entity=config.qpos_dim_per_entity,
        qvel_dim_per_entity=config.qvel_dim_per_entity,
    )
    x_prediction = extract_flat_state(
        data_prediction,
        config.qpos_idx,
        config.qvel_idx,
        dof_per_entity=config.dof_per_entity,
        qpos_dim_per_entity=config.qpos_dim_per_entity,
        qvel_dim_per_entity=config.qvel_dim_per_entity,
    )

    w_hat = controller_feedback_signal(
        x_real,
        x_prediction,
        config,
    )
    u_boost, xi_next = _controller_step(controller_params, t, w_hat, xi)
    u_stab = pre_stabilizing_control(x_real, config)
    u_center = (
        jnp.zeros_like(u_boost)
        if config.control_center is None
        else jnp.asarray(config.control_center, dtype=u_boost.dtype)
    )
    u_policy_raw = u_center + u_boost + u_stab
    u_policy = squash_or_clip_control(u_policy_raw, config)
    u_actuator = policy_to_actuator_control(x_real, u_policy, config)
    omega_next = (x_real, u_policy)

    loss_t = step_loss(t, x_real, u_policy, config)

    ctrl_real = jnp.asarray(u_actuator, dtype=data_real.ctrl.dtype)
    ctrl_prediction = jnp.asarray(u_actuator, dtype=data_prediction.ctrl.dtype)

    data_real_next = mjx.step(mjx_model, data_real.replace(ctrl=ctrl_real))
    data_prediction_next = mjx.step(mjx_model, data_real.replace(ctrl=ctrl_prediction))

    carry_next = (data_real_next, data_prediction_next, xi_next, omega_next)
    outputs = {
        "loss": loss_t,
        "x": x_real,
        "u": u_policy,
        "u_actuator": u_actuator,
        "w": w_hat,
    }
    return carry_next, outputs


def rollout(
    controller_params: Any,
    mjx_model: mjx.Model,
    data_init: RolloutCarry,
    t_end: int,
    config: RolloutConfig,
    qvel_disturbances: jax.Array | None = None,
) -> jax.Array:
    def scan_body(carry: RolloutCarry, t: jax.Array):
        return _scan_step(
            controller_params,
            mjx_model,
            config,
            carry,
            t,
            qvel_disturbances,
        )

    final_carry, outputs = jax.lax.scan(scan_body, data_init, jnp.arange(t_end))
    running = jnp.mean(outputs["loss"])
    x_final = _extract_final_state(final_carry, config)
    return running + terminal_loss(
        t_end,
        x_final,
        config,
    )


def rollout_with_trajectory_and_actuators(
    controller_params: Any,
    mjx_model: mjx.Model,
    data_init: RolloutCarry,
    t_end: int,
    config: RolloutConfig,
    qvel_disturbances: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    def scan_body(carry: RolloutCarry, t: jax.Array):
        return _scan_step(
            controller_params,
            mjx_model,
            config,
            carry,
            t,
            qvel_disturbances,
        )

    final_carry, outputs = jax.lax.scan(scan_body, data_init, jnp.arange(t_end))
    running = jnp.mean(outputs["loss"])
    x_final = _extract_final_state(final_carry, config)
    total = running + terminal_loss(
        t_end,
        x_final,
        config,
    )
    return total, outputs["x"], outputs["u"], outputs["u_actuator"]


__all__ = [
    "LossContext",
    "RolloutConfig",
    "RolloutCarry",
    "controller_feedback_signal",
    "data_with_state",
    "extract_flat_state",
    "policy_to_actuator_control",
    "pre_stabilizing_control",
    "rollout",
    "rollout_with_trajectory_and_actuators",
    "squash_or_clip_control",
    "state_to_qpos_qvel",
    "step_loss",
    "terminal_loss",
]
