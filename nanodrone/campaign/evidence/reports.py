from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from campaign.utils import atomic_write_text, read_json_object

from campaign.evidence.constants import (
    AGGREGATE_QUANTILE_KEYS,
    AGGREGATE_REPORT_METRICS,
    BASELINE_LABEL,
    INFERENCE_TIMING_METRICS,
    METRIC_REPORT_METADATA,
    METRIC_TITLE_BY_NAME,
    VALIDATION_COMPONENT_METRICS,
)
from campaign.evidence.plots import _human_label, _role_label


# ---------------------------------------------------------------------------
# Metric labeling helpers
# ---------------------------------------------------------------------------

def _metric_report_label(metric: str) -> str:
    metadata = METRIC_REPORT_METADATA.get(str(metric), {})
    return str(metadata.get("label", METRIC_TITLE_BY_NAME.get(str(metric), _human_label(str(metric)))))


def _metric_report_direction(metric: str) -> str:
    metadata = METRIC_REPORT_METADATA.get(str(metric), {})
    return str(metadata.get("direction", "Context dependent"))


def _metric_report_description(metric: str) -> str:
    metadata = METRIC_REPORT_METADATA.get(str(metric), {})
    return str(metadata.get("description", "Diagnostic metric recorded for the review."))


def _append_metric_legend(lines: list[str], metrics: tuple[str, ...]) -> None:
    unique_metrics = []
    seen = set()
    for metric in metrics:
        if metric in seen:
            continue
        seen.add(metric)
        unique_metrics.append(metric)
    lines.extend([
        "",
        "## Metric Legend",
        "",
        "| Metric | Direction | Meaning |",
        "| --- | --- | --- |",
    ])
    for metric in unique_metrics:
        lines.append(
            f"| {_metric_report_label(metric)} | {_metric_report_direction(metric)} | "
            f"{_metric_report_description(metric)} |"
        )


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------

def _write_report(path: Path, manifest: dict[str, Any]) -> None:
    """Render report.md for a review manifest, handling both the single-controller
    baseline shape (flat diagnostics) and the paired candidate-vs-incumbent shape
    (label-keyed diagnostics). package_kind == "baseline" selects the layout."""
    baseline = str(manifest.get("package_kind")) == "baseline"
    labels = (BASELINE_LABEL,) if baseline else ("Incumbent", "Candidate")
    focused_metrics = (
        "safety_margin",
        "boundary_clearance",
        "final_goal_distance",
        "time_to_goal",
        "control_delta_rms",
    )

    if baseline:
        lines = [
            "# Baseline Controller Review",
            "",
            f"Goal version: {manifest['goal_version']}",
            f"Guardrail status: {manifest['guardrails']['status']}",
            f"Timed-out folds: {', '.join(manifest.get('timed_out_folds', [])) or 'none'}",
            f"Validation summary: {manifest['validation_summary_path']}",
        ]
    else:
        lines = [
            "# Paired Controller Review",
            "",
            f"Goal version: {manifest['goal_version']}",
            f"Pairing status: {manifest['pairing']['status']}",
            f"Guardrail status: {manifest['guardrails']['status']}",
        ]
    lines.extend([
        "",
        "## Summary",
        "",
        "Review the aggregate behavior first, then use the focused examples as concrete visual checks.",
    ])

    validation_metrics = tuple(manifest["validation_diagnostics"].keys())
    _append_metric_legend(lines, validation_metrics + AGGREGATE_REPORT_METRICS + INFERENCE_TIMING_METRICS + focused_metrics)

    lines.extend([
        "",
        "## Validation Diagnostics",
        "",
        "| Diagnostic | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---:" for _ in labels) + " |",
    ])
    for metric, values in manifest["validation_diagnostics"].items():
        cells = _diagnostic_cells(values, labels, baseline=baseline)
        lines.append(f"| {_metric_report_label(metric)} | {cells} |")

    if baseline:
        aggregate = manifest.get("aggregate_metrics", {})
        if aggregate:
            _append_baseline_aggregate_table(lines, aggregate=aggregate)
    else:
        aggregate = manifest.get("aggregate_metrics_by_label", {})
        if aggregate:
            _append_paired_aggregate_table(lines, aggregate=aggregate, labels=labels)
    timing = manifest.get("inference_timing_diagnostics", {})
    if isinstance(timing, dict):
        _append_inference_timing_appendix(lines, timing=timing, labels=labels)
    if manifest.get("aggregate_plots"):
        lines.extend(["", "Aggregate plots:"])
        for plot in manifest["aggregate_plots"]:
            lines.append(f"- [{plot['name']}]({plot['path']})")
    learning_curves = manifest.get("learning_curves", {})
    if isinstance(learning_curves, dict) and learning_curves.get("plots"):
        lines.extend(["", "Learning curves:"])
        for plot in learning_curves["plots"]:
            lines.append(f"- [{plot['name']}]({plot['path']})")

    lines.extend([
        "",
        "## Focused Examples",
        "",
    ])
    for item in manifest["evidence"]:
        title = _focused_example_title(item)
        lines.extend([
            f"### {title}",
            "",
            f"Category: {item['category']}",
            f"Fold: {item['fold']}",
            f"Validation seed: {item['validation_seed']}",
            f"Rollout index: {item['rollout_index']}",
            f"Video status: {item.get('video_status', 'pending')}",
            "",
            "| Metric | " + " | ".join(labels) + " |",
            "| --- | " + " | ".join("---:" for _ in labels) + " |",
        ])
        diagnostics = item["diagnostics"] if baseline else item["diagnostics_by_label"]
        for metric in focused_metrics:
            cells = _focused_cells(diagnostics, metric, labels, baseline=baseline)
            lines.append(f"| {_metric_report_label(metric)} | {cells} |")
        lines.extend(["", "Plots:"])
        for plot in item["plots"]:
            lines.append(f"- [{plot['name']}]({plot['path']})")
        for unavailable in item["unavailable_plots"]:
            lines.append(f"- {unavailable['name']}: unavailable ({unavailable['reason']})")
        if item.get("videos"):
            lines.extend(["", "Videos:"])
            for video in item["videos"]:
                lines.append(f"- [{video['title']}]({video['path']})")
        lines.append("")

    if baseline:
        lines.extend([
            "",
            "## Feedback Question",
            "",
            "Review the baseline controller evidence and describe undesirable visible behavior, desirable visible behavior, important trade-offs, missing evidence, and initial behavior priorities.",
            "",
        ])
    else:
        lines.extend([
            "",
            "## Feedback Question",
            "",
            "Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.",
            "",
            "Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?",
            "",
            "Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.",
            "",
        ])
    atomic_write_text(path, "\n".join(lines))


def _diagnostic_cells(values: Any, labels: tuple[str, ...], *, baseline: bool) -> str:
    """Right-aligned validation-diagnostic cells: a single scalar for baseline, one per label otherwise."""
    if baseline:
        return _format_report_value(values)
    return " | ".join(_format_report_value(values.get(label)) for label in labels)


def _focused_cells(diagnostics: Any, metric: str, labels: tuple[str, ...], *, baseline: bool) -> str:
    """Right-aligned focused-example cells for one metric: flat lookup for baseline, per-label otherwise."""
    if baseline:
        return _format_report_value(diagnostics.get(metric))
    return " | ".join(_format_report_value(diagnostics[label].get(metric)) for label in labels)


# ---------------------------------------------------------------------------
# Feedback prompt helpers
# ---------------------------------------------------------------------------

def _baseline_feedback_prompt_text(report_path: Path) -> str:
    return "\n".join(
        [
            "# Baseline Feedback Prompt",
            "",
            f"Review the baseline evidence report: {report_path}",
            "",
            "- undesirable visible behavior",
            "- desirable visible behavior",
            "- important trade-offs",
            "- missing evidence",
            "- initial behavior priorities",
            "",
            "Do not use held-out test data during baseline feedback.",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Report formatting helpers
# ---------------------------------------------------------------------------

def _format_report_value(value: Any) -> str:
    if value is None:
        return "NA"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(numeric):
        return "NA"
    return f"{numeric:.6g}"


def _focused_example_title(item: dict[str, Any]) -> str:
    category = str(item.get("category") or "focused_example")
    return category.replace("_", " ").title()


def _aggregate_report_value(summary: Any, key: str = "median") -> Any:
    if isinstance(summary, dict):
        return summary.get(key)
    if key in {"median", "p50"}:
        return summary
    return None


def _aggregate_quantile_report_label(key: str) -> str:
    return "**median**" if key == "p50" else key


def _append_paired_aggregate_table(
    lines: list[str],
    *,
    aggregate: dict[str, dict[str, Any]],
    labels: tuple[str, str],
) -> None:
    label_a, label_b = labels
    lines.extend(["", "## Aggregate Behavior", ""])
    for metric in AGGREGATE_REPORT_METRICS:
        left = aggregate.get(label_a, {}).get(metric)
        right = aggregate.get(label_b, {}).get(metric)
        metric_label = _metric_report_label(metric)
        lines.extend([
            f"### {metric_label}",
            "",
            f"| Quantile | {label_a} | {label_b} | Change |",
            "| --- | ---: | ---: | ---: |",
        ])
        for key in AGGREGATE_QUANTILE_KEYS:
            left_value = _aggregate_report_value(left, key)
            right_value = _aggregate_report_value(right, key)
            change = None if left_value is None or right_value is None else float(right_value) - float(left_value)
            lines.append(
                f"| {_aggregate_quantile_report_label(key)} | {_format_report_value(left_value)} | "
                f"{_format_report_value(right_value)} | {_format_report_value(change)} |"
            )
        lines.append("")


def _append_baseline_aggregate_table(lines: list[str], *, aggregate: dict[str, Any]) -> None:
    lines.extend(["", "## Aggregate Behavior", ""])
    quantile_labels = [_aggregate_quantile_report_label(key) for key in AGGREGATE_QUANTILE_KEYS]
    lines.append(f"| Metric | {' | '.join(quantile_labels)} |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in AGGREGATE_REPORT_METRICS:
        value = aggregate.get(metric)
        values = [
            _format_report_value(_aggregate_report_value(value, key))
            for key in AGGREGATE_QUANTILE_KEYS
        ]
        lines.append(f"| {_metric_report_label(metric)} | {' | '.join(values)} |")


# ---------------------------------------------------------------------------
# Inference timing report helpers
# ---------------------------------------------------------------------------

def _append_inference_timing_appendix(
    lines: list[str],
    *,
    timing: dict[str, Any],
    labels: tuple[str, ...],
) -> None:
    lines.extend(["", "## Inference Timing Appendix", ""])
    lines.append("Timing mode: closed-loop MJX rollout; warm-up excluded.")
    lines.append(f"Timing repeats: {int(timing.get('timing_repeats', 0))}")
    by_label = timing.get("by_label", {})
    unavailable = [label for label in labels if not by_label.get(label, {}).get("available")]
    if unavailable:
        lines.append(f"Unavailable labels: {', '.join(unavailable)}")
    lines.append("")

    if len(labels) == 2:
        label_a, label_b = labels
        for metric in INFERENCE_TIMING_METRICS:
            left = by_label.get(label_a, {}).get("aggregate", {}).get("summaries", {}).get(metric)
            right = by_label.get(label_b, {}).get("aggregate", {}).get("summaries", {}).get(metric)
            lines.extend([
                f"### {_metric_report_label(metric)}",
                "",
                f"| Quantile | {label_a} | {label_b} | Change |",
                "| --- | ---: | ---: | ---: |",
            ])
            for key in AGGREGATE_QUANTILE_KEYS:
                left_value = _aggregate_report_value(left, key)
                right_value = _aggregate_report_value(right, key)
                change = None if left_value is None or right_value is None else float(right_value) - float(left_value)
                lines.append(
                    f"| {_aggregate_quantile_report_label(key)} | {_format_report_value(left_value)} | "
                    f"{_format_report_value(right_value)} | {_format_report_value(change)} |"
                )
            lines.append("")
        return

    label = labels[0]
    lines.append(f"| Metric | {' | '.join(_aggregate_quantile_report_label(key) for key in AGGREGATE_QUANTILE_KEYS)} |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for metric in INFERENCE_TIMING_METRICS:
        summary = by_label.get(label, {}).get("aggregate", {}).get("summaries", {}).get(metric)
        values = [
            _format_report_value(_aggregate_report_value(summary, key))
            for key in AGGREGATE_QUANTILE_KEYS
        ]
        lines.append(f"| {_metric_report_label(metric)} | {' | '.join(values)} |")


# ---------------------------------------------------------------------------
# Validation diagnostic helpers
# ---------------------------------------------------------------------------

def _label_diagnostics(
    entry: dict[str, Any],
    *,
    candidate_run_id: str,
    incumbent_run_id: str,
) -> dict[str, dict[str, float]]:
    diagnostics_by_run = entry["diagnostics"]
    return {
        _role_label(run_id, candidate_run_id=candidate_run_id, incumbent_run_id=incumbent_run_id): values
        for run_id, values in diagnostics_by_run.items()
    }


def _validation_diagnostics_by_label(
    candidate_state: dict[str, Any],
    incumbent_state: dict[str, Any],
    candidate_run_id: str,
    incumbent_run_id: str,
    candidate_summary_path: str | Path,
    incumbent_summary_path: str | Path,
) -> dict[str, dict[str, Any]]:
    raw = {
        "benchmark_score": {
            candidate_run_id: candidate_state.get("validation_benchmark_score_mean"),
            incumbent_run_id: incumbent_state.get("validation_benchmark_score_mean"),
        },
        "mean_cost": {
            candidate_run_id: candidate_state.get("validation_mean_cost_mean"),
            incumbent_run_id: incumbent_state.get("validation_mean_cost_mean"),
        },
    }
    candidate_components = _validation_score_components(candidate_summary_path)
    incumbent_components = _validation_score_components(incumbent_summary_path)
    for metric in VALIDATION_COMPONENT_METRICS:
        candidate_value = candidate_components.get(metric)
        incumbent_value = incumbent_components.get(metric)
        if candidate_value is not None or incumbent_value is not None:
            raw[metric] = {
                candidate_run_id: candidate_value,
                incumbent_run_id: incumbent_value,
            }
    return {
        metric: {
            _role_label(run_id, candidate_run_id=candidate_run_id, incumbent_run_id=incumbent_run_id): value
            for run_id, value in values.items()
        }
        for metric, values in raw.items()
    }


def _validation_score_components(summary_path: str | Path) -> dict[str, Any]:
    path = Path(summary_path)
    if not path.exists():
        return {}
    return read_json_object(path)["folds"][0]["validation_score_components"]


def _validation_diagnostics_for_baseline(
    baseline_state: dict[str, Any],
    summary_path: str | Path,
) -> dict[str, Any]:
    diagnostics = {
        "benchmark_score": baseline_state.get("validation_benchmark_score_mean"),
        "mean_cost": baseline_state.get("validation_mean_cost_mean"),
    }
    components = _validation_score_components(summary_path)
    for metric in VALIDATION_COMPONENT_METRICS:
        if metric in components:
            diagnostics[metric] = components.get(metric)
    return diagnostics


__all__ = [name for name in globals() if not name.startswith("__")]
