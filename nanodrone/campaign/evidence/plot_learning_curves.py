from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


LEARNING_CURVES_FILENAME = "learning_curves.jsonl"


# ---------------------------------------------------------------------------
# Curve dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CurveSource:
    """One fold's learning-curve data file, tagged with its display label."""

    label: str
    fold_name: str
    path: Path


@dataclass(frozen=True)
class CurvePlotResult:
    """Outcome of a learning-curve plot: the written image, its inputs, and any unavailable sources."""

    path: str
    kind: str
    source_paths: list[str]
    point_count: int
    unavailable: list[dict[str, str]]


# ---------------------------------------------------------------------------
# Plot runtime helpers
# ---------------------------------------------------------------------------

def _pyplot():
    cache_root = Path(os.environ.get("TMPDIR", "/tmp"))
    matplotlib_cache = cache_root / "matplotlib"
    xdg_cache = cache_root / "cache"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


# ---------------------------------------------------------------------------
# Curve loading helpers
# ---------------------------------------------------------------------------

def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _read_jsonl_points(path: Path) -> list[dict[str, Any]]:
    points = []
    x_offset = 0
    last_x: int | None = None
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSONL.") from exc
        raw_x = int(payload["global_step"])
        adjusted_x = raw_x + x_offset
        if last_x is not None and adjusted_x < last_x:
            x_offset += last_x + 1 - adjusted_x
            adjusted_x = raw_x + x_offset
        last_x = adjusted_x
        points.append(
            {
                "step": adjusted_x,
                "train_loss": _finite_or_none(payload.get("train_loss")),
                "val_loss": _finite_or_none(payload.get("val_loss")),
                "best_val": _finite_or_none(payload.get("best_val")),
            }
        )
    return points


def read_curve_points(source: CurveSource) -> list[dict[str, Any]]:
    """Read the train/validation curve points from a curve source."""
    return _read_jsonl_points(source.path)


def _fold_dirs_from_run_dir(run_dir: Path) -> list[Path]:
    return sorted(path for path in (run_dir / "folds").glob("fold_*") if path.is_dir())


def curve_sources_from_run_dir(run_dir: Path, *, label: str) -> tuple[list[CurveSource], list[dict[str, str]]]:
    """Collect per-fold learning-curve sources from a run directory, reporting folds without curve data."""
    sources: list[CurveSource] = []
    unavailable: list[dict[str, str]] = []
    for fold_dir in _fold_dirs_from_run_dir(run_dir):
        jsonl_path = fold_dir / LEARNING_CURVES_FILENAME
        if jsonl_path.exists():
            sources.append(CurveSource(label=label, fold_name=fold_dir.name, path=jsonl_path))
        else:
            unavailable.append({"label": label, "fold": fold_dir.name, "reason": "no learning curve JSONL"})
    if not sources and not unavailable:
        unavailable.append({"label": label, "fold": "all", "reason": "no archived fold directories"})
    return sources, unavailable


# ---------------------------------------------------------------------------
# Series and layout helpers
# ---------------------------------------------------------------------------

def _series_from_points(points: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for point in points:
        value = _finite_or_none(point.get(key))
        if value is None:
            continue
        xs.append(float(point["step"]))
        ys.append(float(value))
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _default_smooth_window(count: int) -> int:
    if count < 12:
        return 1
    window = max(5, min(301, int(round(count / 90.0))))
    return window if window % 2 == 1 else window + 1


def _smooth_series(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array
    window = _default_smooth_window(int(array.size))
    if window <= 1 or array.size < 3:
        return array
    window = min(window, int(array.size))
    if window % 2 == 0:
        window = max(1, window - 1)
    if window <= 1:
        return array
    kernel = np.ones((window,), dtype=np.float64) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(array, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _subplot_grid_for_count(count: int, *, small_count_cutoff: int = 2) -> tuple[int, int]:
    if count < 1:
        raise ValueError("Subplot count must be positive.")
    if count <= small_count_cutoff:
        return 1, count
    best: tuple[float, float, int] | None = None
    best_rows = 1
    best_cols = count
    for cols in range(1, count + 1):
        rows = int(np.ceil(count / cols))
        empty = rows * cols - count
        aspect_error = abs((cols / rows) - 1.6)
        score = (float(empty), aspect_error, rows)
        if best is None or score < best:
            best = score
            best_rows = rows
            best_cols = cols
    return best_rows, best_cols


def _fold_title(fold_name: str) -> str:
    text = str(fold_name).strip()
    if text.startswith("fold_"):
        return f"Fold {text.removeprefix('fold_')}"
    return text.replace("_", " ").title() if text else "Fold"


def _series_label(source_label: str, suffix: str, *, include_source_label: bool) -> str:
    return f"{source_label} {suffix}" if include_source_label else suffix


def _sources_by_fold(sources: list[CurveSource]) -> dict[str, list[CurveSource]]:
    grouped: dict[str, list[CurveSource]] = {}
    for source in sources:
        grouped.setdefault(source.fold_name, []).append(source)
    return {fold_name: grouped[fold_name] for fold_name in sorted(grouped)}


# ---------------------------------------------------------------------------
# Plot rendering helpers
# ---------------------------------------------------------------------------

def save_learning_curve_plot(
    sources: list[CurveSource],
    *,
    output_path: Path,
    title: str = "Learning curves",
) -> CurvePlotResult:
    """Render a per-fold grid of train/validation learning curves to output_path and return the plot result."""
    if not sources:
        raise ValueError("At least one curve source is required.")
    plt = _pyplot()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped_sources = _sources_by_fold(sources)
    n_folds = len(grouped_sources)
    n_rows, n_cols = _subplot_grid_for_count(n_folds)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(8.4, max(4.2, 3.3 * n_rows)),
        dpi=130,
        squeeze=False,
        sharex=False,
        sharey=False,
    )
    point_count = 0
    source_paths: list[str] = []
    unavailable: list[dict[str, str]] = []
    color_by_series: dict[tuple[str, str], Any] = {}
    plotted_values: list[np.ndarray] = []
    used_axes = []
    for index, (fold_name, fold_sources) in enumerate(grouped_sources.items()):
        ax = axes[index // n_cols][index % n_cols]
        used_axes.append(ax)
        labels_in_fold = {source.label for source in fold_sources}
        include_source_label = len(labels_in_fold) > 1
        for source in fold_sources:
            try:
                points = read_curve_points(source)
            except Exception as exc:
                unavailable.append({"label": source.label, "fold": source.fold_name, "reason": str(exc)})
                continue
            if not points:
                unavailable.append({"label": source.label, "fold": source.fold_name, "reason": "no plottable points"})
                continue
            source_paths.append(str(source.path))
            train_x, train_y = _series_from_points(points, "train_loss")
            val_x, val_y = _series_from_points(points, "val_loss")
            best_x, best_y = _series_from_points(points, "best_val")
            color = color_by_series.get((source.label, source.fold_name))
            if train_x.size:
                smoothed_train = _smooth_series(train_y)
                (raw_line,) = ax.plot(
                    train_x,
                    train_y,
                    linewidth=0.7,
                    alpha=0.32,
                    label=_series_label(source.label, "train raw", include_source_label=include_source_label),
                )
                color = raw_line.get_color()
                (line,) = ax.plot(
                    train_x,
                    smoothed_train,
                    color=color,
                    linewidth=1.8,
                    alpha=0.9,
                    label=_series_label(source.label, "train smooth", include_source_label=include_source_label),
                )
                color = line.get_color()
                color_by_series[(source.label, source.fold_name)] = color
                point_count += int(train_x.size)
                plotted_values.append(train_y)
            if val_x.size:
                ax.plot(
                    val_x,
                    val_y,
                    color=color,
                    marker="o",
                    markersize=3.2,
                    linewidth=1.4,
                    alpha=0.95,
                    label=_series_label(source.label, "val", include_source_label=include_source_label),
                )
                point_count += int(val_x.size)
                plotted_values.append(val_y)
            elif best_x.size:
                ax.plot(
                    best_x,
                    best_y,
                    color=color,
                    linestyle=":",
                    linewidth=1.5,
                    label=_series_label(source.label, "best val", include_source_label=include_source_label),
                )
                point_count += int(best_x.size)
                plotted_values.append(best_y)
        ax.set_title(_fold_title(fold_name))
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize="x-small", ncol=2)
    for empty_index in range(len(grouped_sources), n_rows * n_cols):
        axes[empty_index // n_cols][empty_index % n_cols].set_visible(False)
    if point_count <= 0:
        plt.close(fig)
        raise ValueError("No plottable learning curve points were found.")
    finite_positive = np.concatenate([
        values[np.isfinite(values) & (values > 0.0)]
        for values in plotted_values
        if np.asarray(values).size
    ]) if plotted_values else np.asarray([], dtype=np.float64)
    if finite_positive.size and float(np.max(finite_positive)) / max(float(np.min(finite_positive)), 1.0e-12) > 8.0:
        for ax in used_axes:
            ax.set_yscale("log")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return CurvePlotResult(
        path=str(output_path),
        kind="learning_curve",
        source_paths=source_paths,
        point_count=point_count,
        unavailable=unavailable,
    )
