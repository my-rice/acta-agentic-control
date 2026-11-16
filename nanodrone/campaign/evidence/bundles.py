from __future__ import annotations

from campaign.utils import records as _records

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from campaign.utils import REPO_ROOT


from src.visualize import (
    fallback_agent_colors,
    infer_agent_colors_from_model,
)

from campaign.utils import (
    append_run_status,
    read_json_object,
    read_run_state,
)

from campaign.evidence.constants import (
    BASELINE_RUN_ID,
    ROBUSTNESS_ALPHA,
    SATURATION_MARGIN_FRACTION,
)


# ---------------------------------------------------------------------------
# Bundle dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalBundle:
    """All arrays, summary, and derived review diagnostics for one run's validation eval at a given fold and seed."""

    run_id: str
    fold_name: str
    seed: int
    eval_dir: Path
    initial_states: np.ndarray
    disturbances: np.ndarray
    trajectories: np.ndarray
    controls: np.ndarray
    actuator_controls: np.ndarray
    costs: np.ndarray
    diagnostics: dict[str, np.ndarray]
    summary: dict[str, Any]
    system_config: dict[str, Any]
    review_diagnostics: dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Array loading and geometry helpers
# ---------------------------------------------------------------------------

def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {str(key): np.asarray(payload[key]) for key in payload.files}


def _load_array(path: Path) -> np.ndarray:
    return np.asarray(np.load(path, allow_pickle=False))


def _entity_state_dim(system_config: dict[str, Any]) -> int:
    return len(system_config["x0"]) // int(system_config["n_agents"])


def _positions(states: np.ndarray, system_config: dict[str, Any]) -> np.ndarray:
    n_agents = int(system_config["n_agents"])
    entity_dim = _entity_state_dim(system_config)
    position_indices = np.asarray(system_config.get("position_indices", [0, 1]), dtype=np.int64)
    reshaped = np.reshape(states, states.shape[:-1] + (n_agents, entity_dim))
    return np.take(reshaped, position_indices, axis=-1)


def _goal_positions(system_config: dict[str, Any]) -> np.ndarray:
    return _positions(np.asarray(system_config["xbar"], dtype=np.float64), system_config)


def _position_error_series_all(trajectories: np.ndarray, system_config: dict[str, Any]) -> np.ndarray:
    positions = _positions(np.asarray(trajectories, dtype=np.float64), system_config)
    goal_positions = _goal_positions(system_config)
    return np.linalg.norm(positions - goal_positions[None, None, :, :], axis=-1)


def _settling_time_from_errors(max_errors: np.ndarray, tolerance: float) -> tuple[float, bool]:
    finite = np.isfinite(max_errors)
    if not finite.all():
        return float(max_errors.shape[0]), False
    inside = max_errors <= float(tolerance)
    suffix_inside = np.logical_and.accumulate(inside[::-1])[::-1]
    candidates = np.flatnonzero(suffix_inside)
    if candidates.size == 0:
        return float(max_errors.shape[0]), False
    return float(candidates[0]), True


def _boundary_clearance_series(bundle: "EvalBundle", rollout_index: int) -> np.ndarray | None:
    bounds = bundle.system_config.get("bounds")
    if bounds is None:
        return None
    bounds_arr = np.asarray(bounds, dtype=np.float64)
    positions = _positions(bundle.trajectories, bundle.system_config)[int(rollout_index)]
    dims = min(positions.shape[-1], bounds_arr.size // 2)
    if dims <= 0:
        return None
    low = bounds_arr[0 : 2 * dims : 2]
    high = bounds_arr[1 : 2 * dims : 2]
    radius = float(bundle.system_config.get("agent_radius", 0.0))
    low_clearance = positions[..., :dims] - low[None, None, :] - radius
    high_clearance = high[None, None, :] - positions[..., :dims] - radius
    return np.min(np.concatenate([low_clearance, high_clearance], axis=-1), axis=(1, 2))


def _min_boundary_clearance(trajectories: np.ndarray, system_config: dict[str, Any]) -> np.ndarray:
    bounds = system_config.get("bounds")
    if bounds is None:
        return np.full((trajectories.shape[0],), np.inf, dtype=np.float64)
    out = []
    fake_bundle = type("_Bundle", (), {"trajectories": trajectories, "system_config": system_config})()
    for rollout_index in range(trajectories.shape[0]):
        series = _boundary_clearance_series(fake_bundle, rollout_index)
        out.append(np.inf if series is None else float(np.nanmin(series)))
    return np.asarray(out, dtype=np.float64)


def _min_pairwise_distance_all(trajectories: np.ndarray, system_config: dict[str, Any]) -> np.ndarray:
    positions = _positions(np.asarray(trajectories, dtype=np.float64), system_config)
    if positions.shape[2] < 2:
        return np.full((positions.shape[0],), np.inf, dtype=np.float64)
    values = []
    for rollout_positions in positions:
        rollout_distances = []
        for step_positions in rollout_positions:
            for first in range(step_positions.shape[0]):
                for second in range(first + 1, step_positions.shape[0]):
                    rollout_distances.append(float(np.linalg.norm(step_positions[first] - step_positions[second])))
        values.append(float(np.nanmin(rollout_distances)) if rollout_distances else np.inf)
    return np.asarray(values, dtype=np.float64)


def _min_obstacle_clearance_all(trajectories: np.ndarray, system_config: dict[str, Any]) -> np.ndarray:
    from campaign.evidence.plots import _combined_clearance_series

    out = []
    fake_bundle = type("_Bundle", (), {"trajectories": trajectories, "system_config": system_config})()
    for rollout_index in range(trajectories.shape[0]):
        series = _combined_clearance_series(fake_bundle, rollout_index)
        out.append(np.inf if series is None else float(np.nanmin(series)))
    return np.asarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Bounds and robustness helpers
# ---------------------------------------------------------------------------

def _bounds_array(system_config: dict[str, Any], low_key: str, high_key: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    low = system_config.get(low_key)
    high = system_config.get(high_key)
    if low is None or high is None:
        return None, None
    return np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)


def _actuator_bounds_for_controls(system_config: dict[str, Any], actuator_controls: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    params = (system_config.get("control_interface") or {}).get("params", {})
    if "rotor_min" in params and "rotor_max" in params:
        low = np.full((actuator_controls.shape[-1],), float(params["rotor_min"]), dtype=np.float64)
        high = np.full((actuator_controls.shape[-1],), float(params["rotor_max"]), dtype=np.float64)
        return low, high
    return None, None


def _near_bounds_fraction(values: np.ndarray, low: np.ndarray | None, high: np.ndarray | None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if low is None or high is None:
        return np.zeros((values.shape[0],), dtype=np.float64)
    low = np.asarray(low, dtype=np.float64).reshape((1, 1, -1))
    high = np.asarray(high, dtype=np.float64).reshape((1, 1, -1))
    width = np.maximum(high - low, 1.0e-12)
    margin = SATURATION_MARGIN_FRACTION * width
    near = (values <= low + margin) | (values >= high - margin)
    return np.mean(near, axis=(1, 2))


def _robustness_summary(values: np.ndarray, *, higher_is_worse: bool = True) -> dict[str, float | None]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {
            "median": None,
            "p05": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
            "tail": None,
            "worst": None,
            "cvar": None,
        }
    quantiles = {
        "p05": float(np.percentile(finite, 5)),
        "p25": float(np.percentile(finite, 25)),
        "p50": float(np.percentile(finite, 50)),
        "p75": float(np.percentile(finite, 75)),
        "p95": float(np.percentile(finite, 95)),
    }
    if higher_is_worse:
        tail = np.sort(finite)[-max(1, int(np.ceil(ROBUSTNESS_ALPHA * finite.size))):]
        cvar_value = float(np.mean(tail))
        tail_quantile = quantiles["p95"]
        worst = float(np.max(finite))
    else:
        tail = np.sort(finite)[: max(1, int(np.ceil(ROBUSTNESS_ALPHA * finite.size)))]
        cvar_value = float(np.mean(tail))
        tail_quantile = quantiles["p05"]
        worst = float(np.min(finite))
    return {
        "median": float(np.median(finite)),
        **quantiles,
        "tail": tail_quantile,
        "worst": worst,
        "cvar": cvar_value,
    }


# ---------------------------------------------------------------------------
# Visualization metadata helpers
# ---------------------------------------------------------------------------

def _fallback_agent_plot_colors(system_config: dict[str, Any], *, alpha: float = 0.92) -> list[np.ndarray] | None:
    n_agents = int(system_config.get("n_agents", 0))
    if n_agents <= 0:
        return None
    palette = fallback_agent_colors(alpha)
    return [
        np.array(palette[agent_index % len(palette)], dtype=np.float32, copy=True)
        for agent_index in range(n_agents)
    ]


def _configured_xml_path(qualitative_config: dict[str, Any]) -> Path | None:
    campaign = qualitative_config.get("campaign", {})
    if not isinstance(campaign, dict) or not campaign.get("xml_path"):
        return None
    xml_path = Path(str(campaign["xml_path"]))
    return xml_path if xml_path.is_absolute() else REPO_ROOT / xml_path


def _agent_plot_colors(
    system_config: dict[str, Any],
    qualitative_config: dict[str, Any],
) -> list[np.ndarray] | None:
    fallback = _fallback_agent_plot_colors(system_config)
    qpos_dim = int(system_config.get("qpos_dim_per_entity") or system_config.get("dof_per_entity") or 0)
    if qpos_dim <= 0:
        return fallback

    try:
        import mujoco
    except ModuleNotFoundError:
        return fallback

    try:
        xml_path = _configured_xml_path(qualitative_config)
        if xml_path is None:
            return fallback
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        return infer_agent_colors_from_model(
            model,
            n_agents=int(system_config["n_agents"]),
            qpos_dim_per_entity=qpos_dim,
            alpha=0.92,
        )
    except Exception:
        return fallback


# ---------------------------------------------------------------------------
# Review diagnostic helpers
# ---------------------------------------------------------------------------

def _time_to_goal(trajectories: np.ndarray, system_config: dict[str, Any], radius: float) -> np.ndarray:
    per_agent_times = _time_to_goal_per_agent(trajectories, system_config, radius=radius)
    return np.max(per_agent_times, axis=1)


def _time_to_goal_per_agent(
    trajectories: np.ndarray,
    system_config: dict[str, Any],
    radius: float,
) -> np.ndarray:
    xbar = np.asarray(system_config["xbar"], dtype=np.float64)
    positions = _positions(np.asarray(trajectories), system_config)
    goal_positions = _positions(xbar, system_config)
    distances = np.linalg.norm(positions - goal_positions[None, None, :, :], axis=-1)
    reached = distances <= float(radius)
    failure_value = float(trajectories.shape[1])
    times = np.full((reached.shape[0], reached.shape[2]), failure_value, dtype=np.float64)
    for rollout_index, rollout_reached in enumerate(reached):
        for agent_index in range(rollout_reached.shape[1]):
            agent_reached = rollout_reached[:, agent_index]
            if np.any(agent_reached):
                times[rollout_index, agent_index] = float(np.argmax(agent_reached))
    return times


def _review_diagnostics(
    *,
    trajectories: np.ndarray,
    controls: np.ndarray,
    actuator_controls: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    system_config: dict[str, Any],
    time_to_goal_radius: float,
) -> dict[str, np.ndarray]:
    trajectories = np.asarray(trajectories, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    actuator_controls = np.asarray(actuator_controls, dtype=np.float64)
    tolerance = float(time_to_goal_radius)
    position_errors = _position_error_series_all(trajectories, system_config)
    max_position_errors = np.max(position_errors, axis=-1)
    settling = [_settling_time_from_errors(errors, tolerance) for errors in max_position_errors]
    settling_time = np.asarray([item[0] for item in settling], dtype=np.float64)
    settled = np.asarray([item[1] for item in settling], dtype=bool)
    final_per_agent = position_errors[:, -1, :]
    final_position_error = np.max(final_per_agent, axis=-1)
    tracking_rmse = np.sqrt(np.mean(np.square(position_errors), axis=(1, 2)))
    min_pairwise_distance = _min_pairwise_distance_all(trajectories, system_config)
    min_dist = float(system_config.get("min_dist", 0.0))
    min_inter_drone_clearance = min_pairwise_distance - min_dist
    min_obstacle_clearance = _min_obstacle_clearance_all(trajectories, system_config)
    boundary_clearance = _min_boundary_clearance(trajectories, system_config)

    if controls.shape[1] <= 1:
        control_delta = np.zeros((controls.shape[0], 0, controls.shape[2]), dtype=np.float64)
    else:
        control_delta = np.diff(controls, axis=1)
    control_smoothness = np.sum(np.linalg.norm(control_delta, axis=-1), axis=1) if control_delta.size else np.zeros((controls.shape[0],), dtype=np.float64)

    policy_low, policy_high = _bounds_array(system_config, "policy_control_low", "policy_control_high")
    actuator_low, actuator_high = _actuator_bounds_for_controls(system_config, actuator_controls)
    policy_saturation = _near_bounds_fraction(controls, policy_low, policy_high)
    actuator_saturation = _near_bounds_fraction(actuator_controls, actuator_low, actuator_high)
    saturation = np.maximum(policy_saturation, actuator_saturation)

    trajectories_finite = np.isfinite(trajectories).all(axis=(1, 2))
    controls_finite = np.isfinite(controls).all(axis=(1, 2))
    safety_clearance = np.minimum.reduce([
        np.where(np.isfinite(min_inter_drone_clearance), min_inter_drone_clearance, np.inf),
        np.where(np.isfinite(min_obstacle_clearance), min_obstacle_clearance, np.inf),
        np.where(np.isfinite(boundary_clearance), boundary_clearance, np.inf),
    ])
    selection_score = (
        final_position_error
        + 0.01 * settling_time
        + np.maximum(0.0, -safety_clearance) * 100.0
        + (~settled).astype(np.float64) * 10.0
        + (~trajectories_finite | ~controls_finite).astype(np.float64) * 1000.0
    )

    control_rms = np.asarray(
        diagnostics.get("control_rms", np.sqrt(np.mean(np.square(controls), axis=(1, 2)))),
        dtype=np.float64,
    )
    if "control_delta_rms" in diagnostics:
        control_delta_rms = np.asarray(diagnostics["control_delta_rms"], dtype=np.float64)
    elif controls.shape[1] <= 1:
        control_delta_rms = np.zeros((controls.shape[0],), dtype=np.float64)
    else:
        control_delta_rms = np.sqrt(np.mean(np.square(np.diff(controls, axis=1)), axis=(1, 2)))
    final_goal_distance = final_position_error
    time_to_goal = _time_to_goal(trajectories, system_config, radius=tolerance)
    arrival_time_spread = np.ptp(_time_to_goal_per_agent(trajectories, system_config, radius=tolerance), axis=1)
    # Paper and human review use the same settling, safety and effort definitions.
    from src.paper_metrics import episode_metrics
    paper = episode_metrics(trajectories, controls, system_config, radius=tolerance)
    settled = np.asarray(paper["settled"])
    settling_time = np.asarray(paper["settling_time_seconds"]) / 0.025
    control_effort = np.asarray(paper["command_effort"])
    success_class_index = np.where(settled, np.where(paper["safe_success"], 0, 1), 2)
    return {
        "success_class_index": success_class_index,
        "settled": settled.astype(np.float64),
        "settling_time": settling_time,
        "final_position_error": final_position_error,
        "tracking_rmse": tracking_rmse,
        "min_pairwise_distance": min_pairwise_distance,
        "min_inter_drone_clearance": min_inter_drone_clearance,
        "min_obstacle_clearance": min_obstacle_clearance,
        "boundary_clearance": boundary_clearance,
        "control_effort": control_effort,
        "control_smoothness": control_smoothness,
        "policy_saturation": policy_saturation,
        "actuator_saturation": actuator_saturation,
        "saturation_fraction": saturation,
        "selection_score": selection_score,
        "control_rms": control_rms,
        "control_delta_rms": control_delta_rms,
        "final_goal_distance": final_goal_distance,
        "time_to_goal": time_to_goal,
        "arrival_time_spread": arrival_time_spread,
        "safety_margin": safety_clearance,
    }


# ---------------------------------------------------------------------------
# Bundle loading and cache helpers
# ---------------------------------------------------------------------------

def load_eval_bundle(
    run_dir: Path,
    run_id: str,
    fold_name: str,
    seed: int,
    *,
    time_to_goal_radius: float,
) -> EvalBundle:
    """Load a run's archived validation eval (arrays, summary, system config) for one fold/seed into an EvalBundle."""
    fold_dir = run_dir / "folds" / fold_name
    eval_dir = fold_dir / "validation_eval" / f"seed_{int(seed)}"
    system_config = read_json_object(fold_dir / "system_config.json")
    required = ("diagnostics.npz", "trajectories.npy", "controls.npy", "actuator_controls.npy",
                "initial_states.npy", "disturbances.npy", "costs.npy", "eval_summary.json")
    missing = [name for name in required if not (eval_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing validation evaluation files {missing}: {eval_dir}. "
            "Complete the run's validation evaluation before reviewing."
        )
    diagnostics = _load_npz(eval_dir / "diagnostics.npz")
    trajectories = _load_array(eval_dir / "trajectories.npy")
    controls = _load_array(eval_dir / "controls.npy")
    actuator_controls = _load_array(eval_dir / "actuator_controls.npy")
    return EvalBundle(
        run_id=run_id,
        fold_name=fold_name,
        seed=int(seed),
        eval_dir=eval_dir,
        initial_states=_load_array(eval_dir / "initial_states.npy"),
        disturbances=_load_array(eval_dir / "disturbances.npy"),
        trajectories=trajectories,
        controls=controls,
        actuator_controls=actuator_controls,
        costs=_load_array(eval_dir / "costs.npy"),
        diagnostics=diagnostics,
        summary=read_json_object(eval_dir / "eval_summary.json"),
        system_config=system_config,
        review_diagnostics=_review_diagnostics(
            trajectories=trajectories,
            controls=controls,
            actuator_controls=actuator_controls,
            diagnostics=diagnostics,
            system_config=system_config,
            time_to_goal_radius=float(time_to_goal_radius),
        ),
    )


def _cached_eval_bundle(
    cache: dict[tuple[str, str, int], EvalBundle],
    run_dir: Path,
    run_id: str,
    fold_name: str,
    seed: int,
    *,
    time_to_goal_radius: float,
) -> EvalBundle:
    key = (run_id, fold_name, int(seed))
    if key not in cache:
        cache[key] = load_eval_bundle(
            run_dir,
            run_id,
            fold_name,
            int(seed),
            time_to_goal_radius=time_to_goal_radius,
        )
    return cache[key]


# ---------------------------------------------------------------------------
# Pairing and run-state helpers
# ---------------------------------------------------------------------------

def _validate_rollout_count(bundle: EvalBundle) -> int:
    rollout_count = int(bundle.initial_states.shape[0])
    arrays = {
        "disturbances.npy": bundle.disturbances,
        "trajectories.npy": bundle.trajectories,
        "controls.npy": bundle.controls,
        "costs.npy": bundle.costs,
    }
    for name, array in arrays.items():
        if int(array.shape[0]) != rollout_count:
            raise ValueError(
                f"Pairing failed: rollout counts differ for {bundle.run_id} {bundle.fold_name} seed_{bundle.seed}; "
                f"{name} has {array.shape[0]} rollouts, expected {rollout_count}."
            )
    for name, values in bundle.review_diagnostics.items():
        if int(values.shape[0]) != rollout_count:
            raise ValueError(
                f"Pairing failed: rollout counts differ for {bundle.run_id} {bundle.fold_name} seed_{bundle.seed}; "
                f"review diagnostic {name!r} has {values.shape[0]} rollouts, expected {rollout_count}."
            )
    return rollout_count


def verify_pairing(candidate: EvalBundle, incumbent: EvalBundle) -> dict[str, Any]:
    """Assert candidate and incumbent bundles share fold, seed, rollout count, initial states, and disturbances."""
    if candidate.fold_name != incumbent.fold_name:
        raise ValueError("Pairing failed: fold names differ.")
    if candidate.seed != incumbent.seed:
        raise ValueError("Pairing failed: validation seeds differ.")
    rollout_count = _validate_rollout_count(candidate)
    if _validate_rollout_count(incumbent) != rollout_count:
        raise ValueError("Pairing failed: rollout counts differ.")
    if not np.array_equal(candidate.initial_states, incumbent.initial_states):
        raise ValueError("Pairing failed: initial_states.npy arrays differ.")
    if not np.array_equal(candidate.disturbances, incumbent.disturbances):
        raise ValueError("Pairing failed: disturbances.npy arrays differ.")
    return {
        "fold": candidate.fold_name,
        "validation_seed": int(candidate.seed),
        "rollout_count": rollout_count,
        "initial_states_match": True,
        "disturbances_match": True,
    }


def _validate_candidate_run(run_dir: Path, expected_run_id: str) -> dict[str, Any]:
    state = read_run_state(run_dir / "run.json")
    if state.get("run_id") != expected_run_id:
        raise RuntimeError(f"Candidate run.json does not match {expected_run_id}.")
    if state.get("status") not in {"evaluated", "awaiting_more_evidence"}:
        raise RuntimeError("Candidate run must be evaluated or awaiting_more_evidence before evidence selection.")
    if state.get("guardrail_status") != "pass":
        raise RuntimeError("Candidate run guardrail_status must be pass before evidence selection.")
    return state


def _validate_baseline_run(run_dir: Path, expected_run_id: str) -> dict[str, Any]:
    """Assert run_000's run.json is evaluated (or in baseline feedback) and guardrail-passing before evidence work; return its state."""
    if expected_run_id != BASELINE_RUN_ID:
        raise RuntimeError(f"Baseline review only supports {BASELINE_RUN_ID}.")
    state = read_run_state(run_dir / "run.json")
    if state.get("run_id") != expected_run_id:
        raise RuntimeError(f"Baseline run.json does not match {expected_run_id}.")
    if state.get("status") not in {"evaluated", "awaiting_baseline_feedback", "baseline_feedback_recorded"}:
        raise RuntimeError("Baseline run must be evaluated before evidence selection.")
    if state.get("guardrail_status") != "pass":
        raise RuntimeError("Baseline run guardrail_status must be pass before evidence selection.")
    return state


def _mark_baseline_awaiting_feedback_if_ready(
    *,
    run_dir: Path,
    qualitative_config: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    if (_records.feedback_record(run_dir)).exists():
        return
    if bool(qualitative_config.get("videos", {}).get("enabled", False)):
        if manifest.get("video_package", {}).get("status") != "complete":
            return
    state = read_run_state(run_dir / "run.json")
    if str(state.get("status")) in {"awaiting_baseline_feedback", "baseline_feedback_recorded"}:
        return
    _records.freeze_review(run_dir)
    state["review_frozen"] = True
    append_run_status(
        run_dir / "run.json",
        state,
        "awaiting_baseline_feedback",
        {
            "baseline_review_manifest_path": str(_records.review_directory(run_dir) / "manifest.json"),
            "baseline_review_report_path": str(_records.review_directory(run_dir) / "report.md"),
            "baseline_review_revision": str(manifest["review_revision"]),
        },
        allow_overwrite=True,
    )


__all__ = [name for name in globals() if not name.startswith("__")]
