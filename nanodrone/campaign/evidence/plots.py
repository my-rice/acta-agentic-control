from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import numpy as np



from src.visualize import (
    matched_axis_limits,
    save_static_distribution_plot,
    save_static_trajectory_3d_plot,
    save_static_trajectory_plot,
)

from campaign.evidence.plot_learning_curves import (
    _pyplot,
    _subplot_grid_for_count,
    curve_sources_from_run_dir,
    save_learning_curve_plot,
)

from campaign.evidence.constants import (
    AGGREGATE_SCOPE,
    DEFAULT_PLOT_SETTINGS,
    METRIC_TITLE_BY_NAME,
    PLOT_TITLE_BY_NAME,
    ROBUSTNESS_ALPHA,
    SATURATION_MARGIN_FRACTION,
    SUCCESS_CLASSES,
)
from campaign.evidence.bundles import (
    EvalBundle,
    _agent_plot_colors,
    _cached_eval_bundle,
    _position_error_series_all,
    _positions,
    _robustness_summary,
    _settling_time_from_errors,
)


# ---------------------------------------------------------------------------
# Geometry and clearance helpers
# ---------------------------------------------------------------------------

def _role_label(run_id: str, *, candidate_run_id: str, incumbent_run_id: str) -> str:
    if str(run_id) == str(candidate_run_id):
        return "Candidate"
    if str(run_id) == str(incumbent_run_id):
        return "Incumbent"
    raise ValueError(f"Run {run_id!r} is neither the candidate nor the incumbent.")


def _rollout_positions(bundle: EvalBundle, rollout_index: int) -> np.ndarray:
    return _positions(bundle.trajectories[int(rollout_index)], bundle.system_config)


def _ellipsoid_clearance_series(bundle: EvalBundle, rollout_index: int) -> np.ndarray | None:
    obstacles = bundle.system_config.get("obstacles") or []
    if not obstacles:
        return None
    positions = _rollout_positions(bundle, rollout_index)
    values = []
    for step_positions in positions:
        margins = []
        for obstacle in obstacles:
            center = np.asarray(obstacle["center"], dtype=np.float64)
            radii = np.asarray(obstacle["radii"], dtype=np.float64)
            dims = min(center.size, radii.size, step_positions.shape[-1])
            normalized = (step_positions[:, :dims] - center[:dims]) / radii[:dims]
            margins.extend((np.sum(np.square(normalized), axis=-1) - 1.0).tolist())
        values.append(float(np.min(margins)) if margins else np.inf)
    return np.asarray(values, dtype=np.float64)


def _box_signed_distance(point: np.ndarray, center: np.ndarray, half_extents: np.ndarray, clearance: float) -> float:
    delta = np.abs(point - center) - (half_extents + float(clearance))
    outside = np.maximum(delta, 0.0)
    outside_distance = float(np.linalg.norm(outside))
    inside_distance = float(np.minimum(np.max(delta), 0.0))
    return outside_distance + inside_distance


def _box_clearance_series(bundle: EvalBundle, rollout_index: int) -> np.ndarray | None:
    boxes = bundle.system_config.get("box_obstacles") or []
    if not boxes:
        return None
    positions = _rollout_positions(bundle, rollout_index)
    values = []
    for step_positions in positions:
        margins = []
        for box in boxes:
            center = np.asarray(box["center"], dtype=np.float64)
            half_extents = np.asarray(box["half_extents"], dtype=np.float64)
            dims = min(center.size, half_extents.size, step_positions.shape[-1])
            clearance = float(box.get("clearance", 0.0)) + float(bundle.system_config.get("agent_radius", 0.0))
            margins.extend(
                _box_signed_distance(point[:dims], center[:dims], half_extents[:dims], clearance)
                for point in step_positions
            )
        values.append(float(np.min(margins)) if margins else np.inf)
    return np.asarray(values, dtype=np.float64)


def _combined_clearance_series(bundle: EvalBundle, rollout_index: int) -> np.ndarray | None:
    series = [
        values for values in (
            _ellipsoid_clearance_series(bundle, rollout_index),
            _box_clearance_series(bundle, rollout_index),
        )
        if values is not None
    ]
    if not series:
        return None
    return np.min(np.stack(series, axis=0), axis=0)


# ---------------------------------------------------------------------------
# Plot metadata and settings helpers
# ---------------------------------------------------------------------------

def _relative_plot(path: Path, evidence_dir: Path) -> str:
    return Path(os.path.relpath(path, evidence_dir)).as_posix()


def _plot_metadata(result: Any, evidence_dir: Path) -> dict[str, Any]:
    return {
        "path": _relative_plot(Path(result.path), evidence_dir),
        "kind": result.kind,
        "xlim": result.xlim,
        "ylim": result.ylim,
    }


def _plot_settings(qualitative_config: dict[str, Any]) -> dict[str, bool]:
    configured = qualitative_config.get("plots", {})
    if not isinstance(configured, dict):
        configured = {}
    return {
        key: bool(configured.get(key, default))
        for key, default in DEFAULT_PLOT_SETTINGS.items()
    }


def _plot_file_metadata(path: Path, evidence_dir: Path, *, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "path": _relative_plot(path, evidence_dir),
        "kind": "image",
        "xlim": None,
        "ylim": None,
    }


def _finite_limits(*arrays: np.ndarray, pad_fraction: float = 0.05, include_zero: bool = True) -> tuple[float, float] | None:
    finite_arrays = []
    for values in arrays:
        array = np.asarray(values, dtype=np.float64).ravel()
        finite = array[np.isfinite(array)]
        if finite.size:
            finite_arrays.append(finite)
    if not finite_arrays:
        return None
    values = np.concatenate(finite_arrays)
    low = float(np.min(values))
    high = float(np.max(values))
    if include_zero:
        low = min(low, 0.0)
        high = max(high, 0.0)
    span = high - low
    pad = (span if span > 0.0 else max(abs(high), 1.0)) * float(pad_fraction)
    return (low - pad, high + pad)


# ---------------------------------------------------------------------------
# Individual plot writers
# ---------------------------------------------------------------------------

def _save_settling_time_plot(
    *,
    series_by_label: dict[str, np.ndarray],
    tolerance: float,
    settling_by_label: dict[str, float],
    output_path: Path,
    title: str,
) -> Any:
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    xlim, ylim = matched_axis_limits(series_by_label, include_zero=True)
    if ylim is not None:
        ylim = (min(0.0, float(ylim[0])), max(float(ylim[1]), float(tolerance) * 1.2))
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=120)
    for label_index, (label, values) in enumerate(series_by_label.items()):
        array = np.asarray(values, dtype=np.float64)
        (line,) = ax.plot(
            np.arange(array.shape[0]),
            array,
            linestyle=_controller_linestyle(label_index),
            label=label,
        )
        settling = settling_by_label.get(label)
        if settling is not None and np.isfinite(float(settling)) and float(settling) < array.shape[0]:
            ax.axvline(float(settling), color=line.get_color(), linestyle=":", linewidth=1.2, alpha=0.75)
    ax.axhspan(0.0, float(tolerance), color="0.75", alpha=0.20, label="position tolerance")
    ax.axhline(float(tolerance), color="0.30", linestyle="--", linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("time step")
    ax.set_ylabel("position error")
    ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return type("_Plot", (), {"path": str(output_path), "kind": "series", "xlim": xlim, "ylim": ylim})()


def _controller_linestyle(index: int) -> str:
    return ("-", "--", ":", "-.")[int(index) % 4]


def _agent_color(agent_colors: Any, agent_index: int) -> tuple[float, ...] | None:
    if agent_colors is None or agent_index >= len(agent_colors):
        return None
    return tuple(float(channel) for channel in np.asarray(agent_colors[agent_index]).ravel()[:4])


def _set_controller_agent_legend(
    ax: Any,
    *,
    controller_labels: list[str],
    agent_colors_by_index: dict[int, Any],
    fontsize: str = "small",
    ncol: int = 1,
) -> None:
    from matplotlib.lines import Line2D

    handles = []
    if len(controller_labels) > 1:
        handles.extend(
            Line2D(
                [0],
                [0],
                color="0.2",
                linestyle=_controller_linestyle(index),
                linewidth=1.8,
                label=label,
            )
            for index, label in enumerate(controller_labels)
        )
    handles.extend(
        Line2D(
            [0],
            [0],
            color=color,
            linestyle="-",
            linewidth=2.2,
            label=f"Drone {agent_index + 1}",
        )
        for agent_index, color in sorted(agent_colors_by_index.items())
    )
    if handles:
        ax.legend(handles=handles, loc="best", fontsize=fontsize, ncol=ncol)


def _save_settling_time_per_drone_plot(
    *,
    errors_by_label: dict[str, np.ndarray],
    tolerance: float,
    agent_colors: Any,
    output_path: Path,
    title: str,
) -> Any:
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {label: np.asarray(errors, dtype=np.float64) for label, errors in errors_by_label.items()}
    if not arrays:
        raise ValueError("At least one error series is required.")
    n_agents = max(array.shape[1] for array in arrays.values())
    n_rows, n_cols = _subplot_grid_for_count(n_agents, small_count_cutoff=3)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.4 * n_cols, 2.7 * n_rows),
        dpi=120,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    ylim = _finite_limits(*arrays.values(), pad_fraction=0.08)
    if ylim is not None:
        ylim = (min(0.0, float(ylim[0])), max(float(ylim[1]), float(tolerance) * 1.2))
    xlim = (0.0, float(max(array.shape[0] for array in arrays.values()) - 1))
    legend_colors = {}
    for agent_index in range(n_agents):
        ax = axes[agent_index // n_cols][agent_index % n_cols]
        color = _agent_color(agent_colors, agent_index)
        for label_index, (label, array) in enumerate(arrays.items()):
            if agent_index >= array.shape[1]:
                continue
            (line,) = ax.plot(
                np.arange(array.shape[0]),
                array[:, agent_index],
                color=color or legend_colors.get(agent_index),
                linestyle=_controller_linestyle(label_index),
                linewidth=1.55,
                label=label,
            )
            legend_colors.setdefault(agent_index, line.get_color())
        ax.axhspan(0.0, float(tolerance), color="0.75", alpha=0.18)
        ax.axhline(float(tolerance), color="0.30", linestyle="--", linewidth=0.9)
        ax.set_title(f"Drone {agent_index + 1}", fontsize="medium")
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(*xlim)
    for empty_index in range(n_agents, n_rows * n_cols):
        axes[empty_index // n_cols][empty_index % n_cols].set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("time step")
    for ax in axes[:, 0]:
        ax.set_ylabel("distance to target")
    _set_controller_agent_legend(
        axes[0][0],
        controller_labels=list(arrays),
        agent_colors_by_index=legend_colors,
        fontsize="x-small",
        ncol=1,
    )
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return type("_Plot", (), {"path": str(output_path), "kind": "multi_series_grid", "xlim": xlim, "ylim": ylim})()


def _save_settling_distance_aggregate_plot(
    *,
    errors_by_label: dict[str, np.ndarray],
    tolerance: float,
    output_path: Path,
    title: str,
) -> Any:
    series_by_label = {
        label: np.max(np.asarray(errors, dtype=np.float64), axis=1)
        for label, errors in errors_by_label.items()
    }
    settling_by_label = {
        label: float(_settling_time_from_errors(np.asarray(series, dtype=np.float64), tolerance)[0])
        for label, series in series_by_label.items()
    }
    return _save_settling_time_plot(
        series_by_label=series_by_label,
        tolerance=tolerance,
        settling_by_label=settling_by_label,
        output_path=output_path,
        title=title,
    )


def _save_success_rate_plot(
    *,
    counts_by_label: dict[str, dict[str, int]],
    output_path: Path,
    title: str,
) -> Any:
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(counts_by_label)
    totals = [max(1, sum(counts_by_label[label].get(category, 0) for category in SUCCESS_CLASSES)) for label in labels]
    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=120)
    bottom = np.zeros((len(labels),), dtype=np.float64)
    colors = {
        "safe_success": "#3A8F5A",
        "unsafe_success": "#D59B2D",
        "failed": "#B84A4A",
    }
    for category in SUCCESS_CLASSES:
        values = np.asarray([
            100.0 * counts_by_label[label].get(category, 0) / totals[index]
            for index, label in enumerate(labels)
        ])
        ax.bar(labels, values, bottom=bottom, label=category.replace("_", " "), color=colors[category])
        bottom += values
    ax.set_title(title)
    ax.set_ylabel("rollouts (%)")
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best", fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return type("_Plot", (), {"path": str(output_path), "kind": "bar", "xlim": None, "ylim": (0.0, 100.0)})()


def _save_robustness_plot(
    *,
    summary_by_label: dict[str, dict[str, dict[str, float | None]]],
    output_path: Path,
    title: str,
) -> Any:
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(summary_by_label)
    metrics = ("cost", "settling_time", "tracking_rmse", "control_effort")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), dpi=120)
    for ax, metric in zip(axes.ravel(), metrics, strict=True):
        x = np.arange(len(labels))
        width = 0.22
        for offset, stat in enumerate(("median", "p95", "worst")):
            values = [
                summary_by_label[label].get(metric, {}).get(stat)
                for label in labels
            ]
            ax.bar(x + (offset - 1) * width, [np.nan if value is None else float(value) for value in values], width, label=stat)
        ax.set_title(METRIC_TITLE_BY_NAME.get(metric, metric).replace("_", " "))
        ax.set_xticks(x, labels)
        ax.grid(True, axis="y", alpha=0.3)
    axes.ravel()[0].legend(loc="best", fontsize="small")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return type("_Plot", (), {"path": str(output_path), "kind": "bar_grid", "xlim": None, "ylim": None})()


# ---------------------------------------------------------------------------
# Evidence plot labels and focused plots
# ---------------------------------------------------------------------------

def _human_label(value: Any) -> str:
    text = str(value).strip().replace("_", " ")
    return text[:1].upper() + text[1:] if text else "Unknown"


def _entry_run_label(entry: dict[str, Any]) -> str:
    evidence_id_value = str(entry.get("evidence_id", ""))
    parts = evidence_id_value.split("_")
    if len(parts) >= 3 and parts[0] == "ev" and parts[1] == "run":
        return f"Run {parts[2]}"
    return "Run"


def _entry_fold_label(entry: dict[str, Any]) -> str:
    fold = str(entry.get("fold", "")).strip()
    if fold.startswith("fold_"):
        return f"Fold {fold.removeprefix('fold_')}"
    return _human_label(fold)


def _evidence_plot_title(entry: dict[str, Any], plot_name: str, *, baseline: bool = False) -> str:
    context = (
        f"{_entry_run_label(entry)} | {_entry_fold_label(entry)} | "
        f"Rollout {int(entry['rollout_index'])}"
    )
    category = _human_label(entry.get("category", "evidence"))
    if baseline:
        category = f"Baseline review - {category}"
    plot_title = PLOT_TITLE_BY_NAME.get(plot_name, _human_label(plot_name))
    return f"{context}\n{category} - {plot_title}"


def _distribution_plot_title(metric: str) -> str:
    return f"Fold diagnostics\n{METRIC_TITLE_BY_NAME.get(metric, _human_label(metric))}"


def _make_evidence_plots(
    *,
    entry: dict[str, Any],
    plot_bundles_by_label: dict[str, EvalBundle],
    plots_dir: Path,
    evidence_dir: Path,
    qualitative_config: dict[str, Any],
    time_to_goal_radius: float,
    baseline: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rollout_index = int(entry["rollout_index"])
    plots: list[dict[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    settings = _plot_settings(qualitative_config)
    if not settings["enabled"]:
        return plots, unavailable

    positions_by_label = {
        label: _rollout_positions(bundle, rollout_index)
        for label, bundle in plot_bundles_by_label.items()
    }
    agent_colors = _agent_plot_colors(next(iter(plot_bundles_by_label.values())).system_config, qualitative_config)
    if all(positions.shape[-1] >= 3 for positions in positions_by_label.values()):
        result = save_static_trajectory_3d_plot(
            positions_by_label=positions_by_label,
            output_path=plots_dir / "trajectory_3d.png",
            title=_evidence_plot_title(entry, "trajectory_3d", baseline=baseline),
            agent_colors=agent_colors,
        )
        plots.append({"name": "trajectory_3d", **_plot_metadata(result, evidence_dir)})
    elif all(positions.shape[-1] >= 2 for positions in positions_by_label.values()):
        result = save_static_trajectory_plot(
            positions_by_label=positions_by_label,
            output_path=plots_dir / "trajectory.png",
            title=_evidence_plot_title(entry, "trajectory", baseline=baseline),
            agent_colors=agent_colors,
        )
        plots.append({"name": "trajectory", **_plot_metadata(result, evidence_dir)})
    else:
        unavailable.append({"name": "trajectory", "reason": "requires at least two position dimensions"})
    if settings["include_goal_distance"]:
        errors_by_label = {
            label: _position_error_series_all(
                bundle.trajectories[rollout_index : rollout_index + 1],
                bundle.system_config,
            )[0]
            for label, bundle in plot_bundles_by_label.items()
        }
        result = _save_settling_time_per_drone_plot(
            errors_by_label=errors_by_label,
            tolerance=float(time_to_goal_radius),
            agent_colors=agent_colors,
            output_path=plots_dir / "settling_time_per_drone.png",
            title=_evidence_plot_title(entry, "settling_time_per_drone", baseline=baseline),
        )
        plots.append({"name": "settling_time_per_drone", **_plot_metadata(result, evidence_dir)})
        result = _save_settling_distance_aggregate_plot(
            errors_by_label=errors_by_label,
            tolerance=float(time_to_goal_radius),
            output_path=plots_dir / "settling_distance_aggregate.png",
            title=_evidence_plot_title(entry, "settling_distance_aggregate", baseline=baseline),
        )
        plots.append({"name": "settling_distance_aggregate", **_plot_metadata(result, evidence_dir)})
    return plots, unavailable


# ---------------------------------------------------------------------------
# Aggregate diagnostics and plots
# ---------------------------------------------------------------------------

def _success_counts(values: np.ndarray) -> dict[str, int]:
    counts = {category: 0 for category in SUCCESS_CLASSES}
    for value in np.asarray(values, dtype=np.int64).ravel():
        category = SUCCESS_CLASSES[int(value)] if 0 <= int(value) < len(SUCCESS_CLASSES) else "failed"
        counts[category] += 1
    return counts


def _aggregate_values_from_bundles(bundles: list[EvalBundle]) -> dict[str, np.ndarray]:
    if not bundles:
        return {}
    metrics = (
        "success_class_index",
        "settling_time",
        "final_position_error",
        "tracking_rmse",
        "safety_margin",
        "min_inter_drone_clearance",
        "min_obstacle_clearance",
        "boundary_clearance",
        "control_effort",
        "control_smoothness",
        "saturation_fraction",
    )
    out = {
        metric: np.concatenate([np.asarray(bundle.review_diagnostics[metric]).reshape(-1) for bundle in bundles])
        for metric in metrics
    }
    out["cost"] = np.concatenate([np.asarray(bundle.costs, dtype=np.float64).reshape(-1) for bundle in bundles])
    final_per_agent = [
        _position_error_series_all(bundle.trajectories, bundle.system_config)[:, -1, :].reshape(-1)
        for bundle in bundles
    ]
    out["final_position_error_per_agent"] = np.concatenate(final_per_agent)
    return out


def _metric_definitions(tolerance: float) -> dict[str, Any]:
    return {
        "aggregate_scope": AGGREGATE_SCOPE,
        "settling_time": f"first time step after which every drone remains within position tolerance {tolerance}",
        "success_rate": "safe_success requires settling plus nonnegative inter-drone, obstacle, and boundary clearance",
        "control_effort": "sum over time and command dimensions of squared policy-control offset from control_center",
        "control_smoothness": "sum over time of Euclidean policy-command increments",
        "actuator_saturation": f"fraction of policy or actuator commands within {SATURATION_MARGIN_FRACTION:.0%} of a limit",
        "robustness": f"median, p95, worst case, and CVaR over the worst {ROBUSTNESS_ALPHA:.0%} tail",
    }


def _configured_validation_pairs(qualitative_config: dict[str, Any]) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for index, protocol_fold in enumerate(qualitative_config["protocol"]["expected_folds"], start=1):
        for seed in protocol_fold["validation_seeds"]:
            key = (f"fold_{index}", int(seed))
            if key not in pairs:
                pairs.append(key)
    return pairs


def _summaries_from_aggregate(values: dict[str, np.ndarray]) -> dict[str, Any]:
    success_counts = _success_counts(values["success_class_index"])
    total = max(1, sum(success_counts.values()))
    return {
        "success_counts": success_counts,
        "success_rate": float(success_counts["safe_success"] / total),
        "settling_time": _robustness_summary(values["settling_time"]),
        "final_position_error": _robustness_summary(values["final_position_error"]),
        "tracking_rmse": _robustness_summary(values["tracking_rmse"]),
        "safety_margin": _robustness_summary(values["safety_margin"], higher_is_worse=False),
        "min_inter_drone_clearance": _robustness_summary(values["min_inter_drone_clearance"], higher_is_worse=False),
        "min_obstacle_clearance": _robustness_summary(values["min_obstacle_clearance"], higher_is_worse=False),
        "boundary_clearance": _robustness_summary(values["boundary_clearance"], higher_is_worse=False),
        "control_effort": _robustness_summary(values["control_effort"]),
        "control_smoothness": _robustness_summary(values["control_smoothness"]),
        "actuator_saturation": _robustness_summary(values["saturation_fraction"]),
        "cost": _robustness_summary(values["cost"]),
    }


def _make_aggregate_plots(
    *,
    qualitative_config: dict[str, Any],
    run_dirs_by_label: dict[str, Path],
    plots_dir: Path,
    evidence_dir: Path,
    time_to_goal_radius: float,
    bundle_cache: dict[tuple[str, str, int], EvalBundle],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, Any]]:
    cache = bundle_cache
    pairs = _configured_validation_pairs(qualitative_config)
    values_by_label = {}
    for label, run_dir in run_dirs_by_label.items():
        run_id = run_dir.name
        bundles = [
            _cached_eval_bundle(
                cache,
                run_dir,
                run_id,
                fold_name,
                seed,
                time_to_goal_radius=time_to_goal_radius,
            )
            for fold_name, seed in pairs
        ]
        values_by_label[label] = _aggregate_values_from_bundles(bundles)
    summaries = {label: _summaries_from_aggregate(values) for label, values in values_by_label.items()}

    plots = []
    settings = _plot_settings(qualitative_config)
    if not settings["enabled"]:
        return plots, values_by_label, summaries, _metric_definitions(float(time_to_goal_radius))
    aggregate_dir = plots_dir / "aggregate"
    if settings["include_goal_distance"]:
        result = save_static_distribution_plot(
            values_by_label={label: values["settling_time"] for label, values in values_by_label.items()},
            output_path=aggregate_dir / "settling_time_distribution.png",
            title=_distribution_plot_title("settling_time"),
            ylabel="time step",
        )
        plots.append({"name": "settling_time_distribution", **_plot_metadata(result, evidence_dir)})
        result = save_static_distribution_plot(
            values_by_label={label: values["final_position_error_per_agent"] for label, values in values_by_label.items()},
            output_path=aggregate_dir / "final_position_error.png",
            title=_distribution_plot_title("final_position_error"),
            ylabel="position error",
        )
        plots.append({"name": "final_position_error", **_plot_metadata(result, evidence_dir)})
    if settings["include_pairwise_distance"]:
        result = save_static_distribution_plot(
            values_by_label={label: values["min_inter_drone_clearance"] for label, values in values_by_label.items()},
            output_path=aggregate_dir / "min_inter_drone_clearance.png",
            title=_distribution_plot_title("min_inter_drone_clearance"),
            ylabel="clearance",
        )
        plots.append({"name": "min_inter_drone_clearance", **_plot_metadata(result, evidence_dir)})
    if settings["include_obstacle_clearance"]:
        for metric, ylabel in (("min_obstacle_clearance", "clearance"), ("boundary_clearance", "clearance")):
            result = save_static_distribution_plot(
                values_by_label={label: values[metric] for label, values in values_by_label.items()},
                output_path=aggregate_dir / f"{metric}.png",
                title=_distribution_plot_title(metric),
                ylabel=ylabel,
            )
            plots.append({"name": metric, **_plot_metadata(result, evidence_dir)})
    if settings["include_policy_controls"]:
        result = save_static_distribution_plot(
            values_by_label={label: values["control_effort"] for label, values in values_by_label.items()},
            output_path=aggregate_dir / "control_effort.png",
            title=_distribution_plot_title("control_effort"),
            ylabel="control effort",
        )
        plots.append({"name": "control_effort", **_plot_metadata(result, evidence_dir)})
    if settings["include_control_delta"]:
        result = save_static_distribution_plot(
            values_by_label={label: values["control_smoothness"] for label, values in values_by_label.items()},
            output_path=aggregate_dir / "control_smoothness.png",
            title=_distribution_plot_title("control_smoothness"),
            ylabel="control delta",
        )
        plots.append({"name": "control_smoothness", **_plot_metadata(result, evidence_dir)})
    if settings["include_fold_diagnostics"]:
        result = _save_success_rate_plot(
            counts_by_label={label: summary["success_counts"] for label, summary in summaries.items()},
            output_path=aggregate_dir / "success_rate.png",
            title="Success rate",
        )
        plots.append({"name": "success_rate", **_plot_metadata(result, evidence_dir)})
        result = _save_robustness_plot(
            summary_by_label=summaries,
            output_path=aggregate_dir / "robustness.png",
            title="Robustness summary",
        )
        plots.append({"name": "robustness", **_plot_metadata(result, evidence_dir)})
    return plots, values_by_label, summaries, _metric_definitions(float(time_to_goal_radius))


# ---------------------------------------------------------------------------
# Auxiliary evidence collectors
# ---------------------------------------------------------------------------

def _collect_learning_curve_evidence(
    *,
    run_dirs_by_label: dict[str, Path],
    plots_dir: Path,
    evidence_dir: Path,
    title: str,
) -> dict[str, Any]:
    sources = []
    unavailable: list[dict[str, str]] = []
    for label, run_dir in run_dirs_by_label.items():
        label_sources, label_unavailable = curve_sources_from_run_dir(run_dir, label=label)
        sources.extend(label_sources)
        unavailable.extend(label_unavailable)
    if not sources:
        return {"available": False, "plots": [], "unavailable": unavailable}
    output_path = plots_dir / "aggregate" / "learning_curves.png"
    try:
        result = save_learning_curve_plot(sources, output_path=output_path, title=title)
    except Exception as exc:
        unavailable.append({"label": "all", "fold": "all", "reason": str(exc)})
        return {"available": False, "plots": [], "unavailable": unavailable}
    plot = _plot_file_metadata(output_path, evidence_dir, name="learning_curves")
    plot.update(
        {
            "kind": result.kind,
            "point_count": int(result.point_count),
            "source_paths": list(result.source_paths),
        }
    )
    return {
        "available": True,
        "plots": [plot],
        "unavailable": unavailable + list(result.unavailable),
    }


__all__ = [name for name in globals() if not name.startswith("__")]
