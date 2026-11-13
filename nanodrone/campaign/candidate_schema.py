"""Allowed candidate settings and validation; independent of controller materialization."""
from __future__ import annotations

import math
from typing import Any


# Keep integer validation and control-interface assignment order explicit.
POSITIVE_INTEGER_FIELDS = (
    "epochs", "early_stopping_patience", "batch_size", "grad_accum_steps", "n_xi", "l",
)
POSITIVE_NUMERIC_FIELDS = frozenset({
    "cvar_alpha", "softmax_beta", "learning_rate",
    "psi_u_inner_output_gain", "controller_input_clip",
})
CONTROL_INTERFACE_FIELDS = (
    "pre_stab_kp_xy", "pre_stab_kd_xy", "pre_stab_kp_z", "pre_stab_kd_z",
    "pre_stab_max_tilt", "pre_stab_max_thrust_delta", "pre_stab_kp_yaw",
    "pre_stab_max_yaw_rate", "roll_kp", "roll_kd", "pitch_kp", "pitch_kd", "yaw_rate_kp",
)
NONNEGATIVE_NUMERIC_FIELDS = frozenset({
    "grad_clip_norm", "std_ini_param", "output_amplification", "control_margin",
    "alpha_terminal", "pre_stab_K", "early_stopping_epsilon",
}) | frozenset(CONTROL_INTERFACE_FIELDS)
STRUCTURED_FIELDS = frozenset({
    "q_diag_per_entity", "controller_input_scales", "controller_input_clips", "loss_weights",
})

POSITIVE_FIELDS = frozenset(POSITIVE_INTEGER_FIELDS) | POSITIVE_NUMERIC_FIELDS
NONNEGATIVE_FIELDS = NONNEGATIVE_NUMERIC_FIELDS
ALLOWED_TOP_LEVEL_KEYS = POSITIVE_FIELDS | NONNEGATIVE_FIELDS | STRUCTURED_FIELDS | {"objective"}

ALLOWED_OBJECTIVES = frozenset({"mean", "cvar", "softmax", "worst_case"})
ALLOWED_CONTROLLER_INPUTS = frozenset({"imc_residual"})
ALLOWED_LOSS_KEYS = frozenset(
    {
        "state_l2_running",
        "state_l2_terminal",
        "control_l2_running",
        "pairwise_distance_barrier_running",
        "ellipsoid_obstacle_running",
        "box_obstacle_running",
        "box_bounds_running",
    }
)
FORBIDDEN_KEYS = frozenset(
    {
        "x0",
        "xbar",
        "std_ini",
        "init_noise_mask_per_entity",
        "qvel_disturbance",
        "bounds",
        "obstacles",
        "box_obstacles",
        "obstacle_threshold_per_agent",
        "agent_radius",
        "collision_security_margin",
        "min_dist",
        "t_end",
        "n_agents",
        "dof_per_entity",
        "qpos_dim_per_entity",
        "qvel_dim_per_entity",
        "qpos_idx",
        "qvel_idx",
        "position_indices",
        "quaternion_indices_per_entity",
        "control_interface",
        "arm_length",
        "yaw_reaction_coeff",
        "rotor_min",
        "rotor_max",
        "pre_stab_mode",
        "policy_control_low",
        "policy_control_high",
        "control_center",
        "resample_train_batch",
        "control_squash",
        "zero_nominal_prediction",
        "epsilon",
    }
)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _walk_mapping_keys(value: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key))
            keys.update(_walk_mapping_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(_walk_mapping_keys(child))
    return keys


def validate_candidate_config(candidate: dict[str, Any]) -> None:
    """Validate a candidate config: only allowed keys, no forbidden benchmark keys, and in-range objective/numeric/loss fields."""
    unknown = sorted(set(candidate) - ALLOWED_TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(f"Unsupported candidate keys: {unknown}")

    forbidden = sorted(_walk_mapping_keys(candidate) & FORBIDDEN_KEYS)
    if forbidden:
        raise ValueError(f"Candidate attempts to modify forbidden benchmark keys: {forbidden}")

    if candidate["epochs"] != 1000000 or candidate["early_stopping_epsilon"] is not None:
        raise ValueError("Campaign budget is wall-clock only: epochs=1000000, early_stopping_epsilon=null are frozen.")

    objective = str(candidate["objective"])
    if objective not in ALLOWED_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}.")

    for field in POSITIVE_FIELDS:
        if not _is_finite_number(candidate[field]) or float(candidate[field]) <= 0.0:
            raise ValueError(f"{field} must be a positive finite number.")

    for field in NONNEGATIVE_FIELDS:
        if field == "early_stopping_epsilon" and candidate[field] is None:
            continue
        if not _is_finite_number(candidate[field]) or float(candidate[field]) < 0.0:
            raise ValueError(f"{field} must be a non-negative finite number.")

    if not (0.0 < float(candidate["cvar_alpha"]) < 1.0):
        raise ValueError("cvar_alpha must be in (0, 1).")
    if not (0.0 <= float(candidate["control_margin"]) < 1.0):
        raise ValueError("control_margin must be in [0, 1).")

    for field in POSITIVE_INTEGER_FIELDS:
        value = candidate[field]
        if int(value) != value:
            raise ValueError(f"{field} must be integer-valued.")

    q_diag = candidate["q_diag_per_entity"]
    if len(q_diag) != 13 or any((not _is_finite_number(v) or float(v) < 0.0) for v in q_diag):
        raise ValueError("q_diag_per_entity must contain 13 non-negative finite values.")

    for block_name, scale in candidate["controller_input_scales"].items():
        if block_name not in ALLOWED_CONTROLLER_INPUTS:
            raise ValueError(f"Unsupported controller input scale key {block_name!r}.")
        if not _is_finite_number(scale):
            raise ValueError(f"Controller input scale for {block_name!r} must be finite.")

    for block_name, clip in candidate["controller_input_clips"].items():
        if block_name not in ALLOWED_CONTROLLER_INPUTS:
            raise ValueError(f"Unsupported controller input clip key {block_name!r}.")
        if clip is not None and (not _is_finite_number(clip) or float(clip) <= 0.0):
            raise ValueError(f"Controller input clip for {block_name!r} must be positive or None.")

    loss_keys = set(candidate["loss_weights"])
    if loss_keys != ALLOWED_LOSS_KEYS:
        missing = sorted(ALLOWED_LOSS_KEYS - loss_keys)
        extra = sorted(loss_keys - ALLOWED_LOSS_KEYS)
        raise ValueError(f"loss_weights must match the fixed loss-key set. Missing={missing}; extra={extra}.")
    for key, weight in candidate["loss_weights"].items():
        if not _is_finite_number(weight) or float(weight) < 0.0:
            raise ValueError(f"Loss weight {key!r} must be non-negative and finite.")
