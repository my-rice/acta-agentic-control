from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from campaign.utils.artifacts import atomic_write_json, json_safe, read_json_object
from campaign.utils.config import validate_protocol_against_prepare
from campaign.utils.paths import archive_fold_name, campaign_path, configured_archive_folds
from campaign.utils.run_state import parse_run_id


REQUIRED_EVAL_FILES = (
    "trajectories.npy",
    "controls.npy",
    "actuator_controls.npy",
    "costs.npy",
    "initial_states.npy",
    "disturbances.npy",
    "diagnostics.npz",
    "eval_summary.json",
)
CONTROL_BOUNDS_TOL = 1e-6


# ---------------------------------------------------------------------------
# Guardrail record and array helpers
# ---------------------------------------------------------------------------

def _guardrail_record(
    name: str,
    message: str,
    details: dict[str, Any] | None = None,
    *,
    status: str | None = None,
) -> dict[str, Any]:
    record = {"name": name}
    if status is not None:
        record["status"] = status
    record["message"] = message
    record["details"] = json_safe(details or {})
    return record


def _load_numeric_array(path: Path) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    if isinstance(array, np.lib.npyio.NpzFile):
        array.close()
        raise ValueError(f"Expected .npy array, got archive: {path}")
    return np.asarray(array)


def _as_numeric_vector(value: Any, *, key: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{key} must be a 1D numeric vector.")
    return array


def _nested_get(payload: dict[str, Any], dotted_key: str) -> tuple[bool, Any]:
    current: Any = payload
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(float(left), float(right), rtol=1e-12, atol=1e-12))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_values_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_values_equal(left[key], right[key]) for key in left)
    return left == right


# ---------------------------------------------------------------------------
# System dimension and metric threshold helpers
# ---------------------------------------------------------------------------

def _system_control_dim(system_config: dict[str, Any]) -> int:
    return int(system_config["n_agents"]) * int(system_config["controls_per_entity"])


def _system_state_dim(system_config: dict[str, Any]) -> int:
    if "x0" in system_config:
        return len(system_config["x0"])
    return int(system_config["n_agents"]) * (
        int(system_config.get("qpos_dim_per_entity") or system_config["dof_per_entity"])
        + int(system_config.get("qvel_dim_per_entity") or system_config["dof_per_entity"])
    )


def _metric_threshold_diagnostics(summary: dict[str, Any], thresholds: dict[str, Any]) -> list[dict[str, Any]]:
    diagnostics = []
    for metric_name, threshold_name, threshold in (
        ("mean_collisions", "collision_threshold", float(thresholds["collision_threshold"])),
        (
            "mean_obstacle_violations",
            "obstacle_violation_threshold",
            float(thresholds["obstacle_violation_threshold"]),
        ),
        (
            "mean_box_obstacle_violations",
            "box_obstacle_violation_threshold",
            float(thresholds["box_obstacle_violation_threshold"]),
        ),
    ):
        value = summary.get(metric_name)
        finite_value = isinstance(value, (int, float)) and np.isfinite(float(value))
        within_threshold = bool(finite_value and float(value) <= threshold)
        diagnostics.append(
            _guardrail_record(
                name=metric_name,
                message=(
                    f"{metric_name} is within the diagnostic threshold."
                    if within_threshold
                    else f"{metric_name} exceeds the diagnostic threshold or is missing."
                ),
                details={
                    "metric": metric_name,
                    "value": value,
                    "threshold_name": threshold_name,
                    "threshold": threshold,
                    "within_threshold": within_threshold,
                },
            )
        )
    return diagnostics


# ---------------------------------------------------------------------------
# Guardrail evaluation
# ---------------------------------------------------------------------------

def evaluate_guardrails(
    run_dir: str | Path,
    *,
    qualitative_config: dict[str, Any],
    prepare_config: dict[str, Any],
    base_system_config: dict[str, Any],
) -> dict[str, Any]:
    """Classify a candidate run archive as pass/invalid under fixed guardrails.

    The checks enforce the prepared qualitative protocol: expected folds, required
    artifacts, metadata/system consistency, rollout counts, array shapes, finite
    values, and control bounds. Threshold-only outcome metrics are emitted as
    diagnostics, so behavioral warnings stay separate from
    archive-invalidating protocol failures.
    """

    validate_protocol_against_prepare(qualitative_config, prepare_config)
    run_dir = Path(run_dir)
    protocol = qualitative_config["protocol"]
    guardrails = qualitative_config["guardrails"]
    diagnostic_thresholds = qualitative_config["diagnostics"]
    expected_protocol_folds = protocol["expected_folds"]
    expected_rollouts = int(protocol["validation_n_rollouts_per_seed"])
    expected_archive_folds = list(configured_archive_folds(qualitative_config))

    checks: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []

    def add(name: str, passed: bool, message: str, details: dict[str, Any] | None = None) -> None:
        checks.append(_guardrail_record(name, message, details, status="pass" if passed else "invalid"))

    def add_diagnostic(name: str, message: str, details: dict[str, Any] | None = None) -> None:
        diagnostics.append(_guardrail_record(name, message, details))

    try:
        parse_run_id(run_dir.name)
        add("run_id", True, "Run directory name is a valid run ID.", {"run_id": run_dir.name})
    except ValueError as exc:
        add("run_id", False, str(exc), {"run_id": run_dir.name})

    folds_dir = run_dir / "folds"
    if not folds_dir.is_dir():
        add("fold_archive_shape", False, "Missing folds directory.", {"path": folds_dir})
        return {
            "status": "invalid",
            "run_dir": str(run_dir),
            "checks": checks,
            "diagnostics": diagnostics,
        }

    actual_folds = sorted(child.name for child in folds_dir.iterdir() if child.is_dir())
    add(
        "fold_archive_shape",
        actual_folds == expected_archive_folds,
        "Archive contains exactly the expected fold directories."
        if actual_folds == expected_archive_folds
        else "Archive fold directories do not match the fixed protocol.",
        {"expected": expected_archive_folds, "actual": actual_folds},
    )

    for fold_index, protocol_fold in enumerate(expected_protocol_folds):
        fold_name = archive_fold_name(fold_index)
        fold_dir = folds_dir / fold_name
        protocol_name = str(protocol_fold["name"])
        expected_seeds = [int(seed) for seed in protocol_fold["validation_seeds"]]

        checkpoint_path = fold_dir / "controller.eqx"
        meta_path = fold_dir / "controller.eqx.meta.json"
        system_config_path = fold_dir / "system_config.json"
        fold_result_path = fold_dir / "fold_result.json"
        for artifact_name, path in (
            ("checkpoint", checkpoint_path),
            ("checkpoint_metadata", meta_path),
            ("system_config", system_config_path),
            ("fold_result", fold_result_path),
        ):
            add(
                f"{fold_name}.{artifact_name}_exists",
                path.exists(),
                f"{artifact_name} exists for {fold_name}."
                if path.exists()
                else f"Missing {artifact_name} for {fold_name}.",
                {"path": path},
            )

        if not (meta_path.exists() and system_config_path.exists()):
            continue

        try:
            metadata = read_json_object(meta_path)
            system_config = read_json_object(system_config_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            add(f"{fold_name}.metadata_readable", False, str(exc))
            continue

        controller = metadata.get("controller")
        rollout = metadata.get("rollout")
        meta_system_config = metadata.get("system_config")
        required_controller_keys = ("n", "m", "n_xi", "l")
        required_rollout_keys = (
            "ctrl_low",
            "ctrl_high",
            "actuator_ctrl_low",
            "actuator_ctrl_high",
            "control_center",
            "control_interface",
            "controller_input_dim",
            "controller_input_clip",
            "control_squash",
            "control_margin",
        )
        pbc_ok = isinstance(controller, dict) and isinstance(rollout, dict)
        pbc_ok = pbc_ok and all(key in controller for key in required_controller_keys)
        pbc_ok = pbc_ok and all(key in rollout for key in required_rollout_keys)
        if pbc_ok:
            try:
                pbc_ok = (
                    int(controller["n_xi"]) > 0
                    and int(controller["l"]) > 0
                    and int(controller["n"]) == int(rollout["controller_input_dim"])
                )
            except (TypeError, ValueError):
                pbc_ok = False
        add(
            f"{fold_name}.pbc_ren_metadata",
            bool(pbc_ok),
            "PBC/REN metadata fields are intact."
            if pbc_ok
            else "PBC/REN metadata fields are missing or inconsistent.",
            {
                "controller_required": required_controller_keys,
                "rollout_required": required_rollout_keys,
            },
        )
        if not (isinstance(controller, dict) and isinstance(rollout, dict)):
            continue

        try:
            state_dim = _system_state_dim(system_config)
            control_dim = _system_control_dim(system_config)
            policy_low = _as_numeric_vector(system_config["policy_control_low"], key="policy_control_low")
            policy_high = _as_numeric_vector(system_config["policy_control_high"], key="policy_control_high")
            actuator_low = _as_numeric_vector(rollout["actuator_ctrl_low"], key="actuator_ctrl_low")
            actuator_high = _as_numeric_vector(rollout["actuator_ctrl_high"], key="actuator_ctrl_high")
        except (KeyError, TypeError, ValueError) as exc:
            add(f"{fold_name}.dimension_sources", False, str(exc))
            continue

        dimensions_ok = (
            int(controller.get("m", -1)) == control_dim
            and policy_low.shape == (control_dim,)
            and policy_high.shape == (control_dim,)
            and actuator_low.shape == actuator_high.shape
        )
        if isinstance(meta_system_config, dict):
            try:
                dimensions_ok = dimensions_ok and _system_control_dim(meta_system_config) == control_dim
                dimensions_ok = dimensions_ok and _system_state_dim(meta_system_config) == state_dim
            except (KeyError, TypeError, ValueError):
                dimensions_ok = False
        add(
            f"{fold_name}.controller_system_dimensions",
            dimensions_ok,
            "Controller, metadata, and system dimensions match."
            if dimensions_ok
            else "Controller, metadata, and system dimensions do not match.",
            {
                "state_dim": state_dim,
                "control_dim": control_dim,
                "controller_m": controller.get("m"),
                "actuator_dim": int(actuator_low.shape[0]),
            },
        )

        changed_immutable: list[str] = []
        checked_immutable: list[str] = []
        for key in prepare_config.get("immutable_protocol_keys", ()):
            base_has, base_value = _nested_get(base_system_config, str(key))
            candidate_has, candidate_value = _nested_get(system_config, str(key))
            if not base_has:
                continue
            checked_immutable.append(str(key))
            if not candidate_has or not _values_equal(base_value, candidate_value):
                changed_immutable.append(str(key))
        add(
            f"{fold_name}.immutable_benchmark_fields",
            not changed_immutable,
            "Immutable benchmark fields match the base system config."
            if not changed_immutable
            else "Immutable benchmark fields differ from the base system config.",
            {"checked": checked_immutable, "changed": changed_immutable},
        )

        validation_eval_dir = fold_dir / "validation_eval"
        expected_seed_dirs = [f"seed_{seed}" for seed in expected_seeds]
        actual_seed_dirs = sorted(child.name for child in validation_eval_dir.iterdir() if child.is_dir()) if validation_eval_dir.is_dir() else []
        add(
            f"{fold_name}.validation_seeds",
            actual_seed_dirs == expected_seed_dirs,
            "Validation seed directories match the fixed protocol."
            if actual_seed_dirs == expected_seed_dirs
            else "Validation seed directories do not match the fixed protocol.",
            {
                "protocol_fold": protocol_name,
                "expected": expected_seed_dirs,
                "actual": actual_seed_dirs,
            },
        )

        for seed in expected_seeds:
            eval_dir = validation_eval_dir / f"seed_{seed}"
            missing_files = [name for name in REQUIRED_EVAL_FILES if not (eval_dir / name).exists()]
            add(
                f"{fold_name}.seed_{seed}.required_eval_artifacts",
                not missing_files,
                "Required evaluation artifacts exist."
                if not missing_files
                else "Missing required evaluation artifacts.",
                {"eval_dir": eval_dir, "missing": missing_files},
            )
            if missing_files:
                continue

            try:
                arrays = {
                    "trajectories": _load_numeric_array(eval_dir / "trajectories.npy"),
                    "controls": _load_numeric_array(eval_dir / "controls.npy"),
                    "actuator_controls": _load_numeric_array(eval_dir / "actuator_controls.npy"),
                    "costs": _load_numeric_array(eval_dir / "costs.npy"),
                    "initial_states": _load_numeric_array(eval_dir / "initial_states.npy"),
                    "disturbances": _load_numeric_array(eval_dir / "disturbances.npy"),
                }
                with np.load(eval_dir / "diagnostics.npz", allow_pickle=False) as payload:
                    diagnostics_keys = sorted(str(key) for key in payload.files)
                summary = read_json_object(eval_dir / "eval_summary.json")
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                add(f"{fold_name}.seed_{seed}.artifacts_readable", False, str(exc))
                continue

            rollout_counts = {name: int(array.shape[0]) for name, array in arrays.items() if array.ndim >= 1}
            rollout_counts["eval_summary"] = int(summary.get("n_rollouts", -1))
            rollout_count_ok = all(count == expected_rollouts for count in rollout_counts.values())
            add(
                f"{fold_name}.seed_{seed}.rollout_count",
                rollout_count_ok,
                "Rollout counts match the fixed protocol."
                if rollout_count_ok
                else "Rollout counts do not match the fixed protocol.",
                {"expected": expected_rollouts, "actual": rollout_counts},
            )

            shape_ok = (
                arrays["trajectories"].ndim == 3
                and arrays["trajectories"].shape[-1] == state_dim
                and arrays["controls"].ndim == 3
                and arrays["controls"].shape[-1] == control_dim
                and arrays["actuator_controls"].ndim == 3
                and arrays["actuator_controls"].shape[-1] == int(actuator_low.shape[0])
                and arrays["costs"].ndim == 1
                and arrays["initial_states"].ndim == 2
                and arrays["initial_states"].shape[-1] == state_dim
                and arrays["disturbances"].ndim >= 2
            )
            add(
                f"{fold_name}.seed_{seed}.array_shapes",
                shape_ok,
                "Evaluation array shapes match controller/system dimensions."
                if shape_ok
                else "Evaluation array shapes do not match controller/system dimensions.",
                {name: array.shape for name, array in arrays.items()},
            )

            add(
                f"{fold_name}.seed_{seed}.diagnostics_present",
                bool(diagnostics_keys),
                "Diagnostics archive contains diagnostic arrays."
                if diagnostics_keys
                else "Diagnostics archive is empty.",
                {"keys": diagnostics_keys},
            )

            finite_checks = (
                ("trajectories", "require_finite_trajectories"),
                ("controls", "require_finite_policy_controls"),
                ("actuator_controls", "require_finite_actuator_controls"),
                ("costs", "require_finite_costs"),
            )
            for array_name, config_key in finite_checks:
                if not bool(guardrails.get(config_key, True)):
                    continue
                finite = bool(np.isfinite(arrays[array_name]).all())
                add(
                    f"{fold_name}.seed_{seed}.{array_name}_finite",
                    finite,
                    f"{array_name} are finite." if finite else f"{array_name} contain non-finite values.",
                    {"array": array_name},
                )

            policy_bounds_ok = bool(
                np.all(arrays["controls"] >= policy_low.reshape((1, 1, -1)) - CONTROL_BOUNDS_TOL)
                and np.all(arrays["controls"] <= policy_high.reshape((1, 1, -1)) + CONTROL_BOUNDS_TOL)
            )
            add(
                f"{fold_name}.seed_{seed}.policy_control_bounds",
                policy_bounds_ok,
                "Policy controls are within bounds."
                if policy_bounds_ok
                else "Policy controls exceed fixed bounds.",
                {"low": policy_low, "high": policy_high},
            )

            actuator_bounds_ok = bool(
                np.all(arrays["actuator_controls"] >= actuator_low.reshape((1, 1, -1)) - CONTROL_BOUNDS_TOL)
                and np.all(arrays["actuator_controls"] <= actuator_high.reshape((1, 1, -1)) + CONTROL_BOUNDS_TOL)
            )
            add(
                f"{fold_name}.seed_{seed}.actuator_control_bounds",
                actuator_bounds_ok,
                "Actuator controls are within bounds."
                if actuator_bounds_ok
                else "Actuator controls exceed fixed bounds.",
                {"low": actuator_low, "high": actuator_high},
            )

            nonfinite_rollouts = int(summary.get("nonfinite_rollouts", 0))
            max_nonfinite = int(guardrails.get("max_nonfinite_rollouts", 0))
            add(
                f"{fold_name}.seed_{seed}.nonfinite_rollout_threshold",
                nonfinite_rollouts <= max_nonfinite,
                "Non-finite rollout count is within the fixed threshold."
                if nonfinite_rollouts <= max_nonfinite
                else "Non-finite rollout count exceeds the fixed threshold.",
                {"value": nonfinite_rollouts, "threshold": max_nonfinite},
            )

            for diagnostic in _metric_threshold_diagnostics(summary, diagnostic_thresholds):
                add_diagnostic(
                    f"{fold_name}.seed_{seed}.{diagnostic['name']}",
                    diagnostic["message"],
                    diagnostic["details"],
                )

    status = "pass" if all(check["status"] == "pass" for check in checks) else "invalid"
    return {
        "status": status,
        "run_dir": str(run_dir),
        "checks": checks,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Guardrail result persistence
# ---------------------------------------------------------------------------

def write_guardrails_result(
    run_dir: str | Path,
    result: dict[str, Any],
) -> Path:
    """Atomically write a run's guardrails.json (status pass/invalid), refusing to overwrite an existing one."""
    status = result.get("status")
    if status not in {"pass", "invalid"}:
        raise ValueError("Guardrail result status must be 'pass' or 'invalid'.")
    path = Path(run_dir) / "guardrails.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable guardrail result {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, result)
    return path


# ---------------------------------------------------------------------------
# Held-out test path guards
# ---------------------------------------------------------------------------

def assert_no_test_output_path(path: str | Path) -> None:
    """Raise if a path points into held-out test evaluation outputs, which are off-limits during search."""
    path = Path(path)
    parts = {part.lower() for part in path.parts}
    test_markers = {"test", "tests", "held_out_test", "test_outputs"}
    output_markers = {"eval", "evaluation", "evaluations", "outputs", "results"}
    if parts & test_markers and parts & output_markers:
        raise ValueError(f"Search-time code must not access held-out test output path: {path}")
    if "eval" in parts and any(part.startswith("test") for part in parts):
        raise ValueError(f"Search-time code must not access held-out test output path: {path}")


def assert_configured_paths_are_not_test_outputs(qualitative_config: dict[str, Any]) -> None:
    """Assert that none of the configured campaign paths resolve into held-out test outputs."""
    for key in qualitative_config["paths"]:
        assert_no_test_output_path(campaign_path(qualitative_config, key))
