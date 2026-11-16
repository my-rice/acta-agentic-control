"""Fixed benchmark scoring and aggregation across a fold's validation seeds."""
from __future__ import annotations

from typing import Any

import numpy as np

from campaign.utils import metric_value


def required_metric_keys(weights: dict[str, float]) -> list[str]:
    keys = []
    for key in weights:
        keys.append(key[len("negative_") :] if key.startswith("negative_") else key)
    return sorted(set(keys))


def validate_required_metrics(summary: dict[str, Any], weights: dict[str, float]) -> None:
    """Check that every metric referenced by the score weights is present and finite in the summary."""
    missing = [key for key in required_metric_keys(weights) if key not in summary]
    if missing:
        raise KeyError(f"Evaluation summary is missing required metric keys: {missing}")

    invalid = []
    for key in required_metric_keys(weights):
        value = summary[key]
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            invalid.append(key)
            continue
        if not np.isfinite(numeric):
            invalid.append(key)
    if invalid:
        raise ValueError(f"Evaluation summary has non-finite required metric values: {invalid}")


def validation_score(summary: dict[str, Any], general_config: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Compute the weighted validation benchmark score and its per-metric components from an eval summary."""
    weights = dict(general_config["validation_score_weights"])
    validate_required_metrics(summary, weights)
    components: dict[str, float] = {}
    score = 0.0
    for key, weight in weights.items():
        if key.startswith("negative_"):
            source_key = key[len("negative_") :]
            raw_value = metric_value(summary, source_key)
            value = max(0.0, -raw_value)
        else:
            value = metric_value(summary, key)
        components[key] = float(value)
        score += float(weight) * float(value)
    return float(score), components


def mean_finite_metric(summaries: list[dict[str, Any]], key: str) -> float | None:
    values = [metric_value(summary, key, default=np.nan) for summary in summaries]
    finite = [value for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def aggregate_validation_results(
    validation_results: list[dict[str, Any]],
    general_config: dict[str, Any],
) -> tuple[float, dict[str, float], list[float]]:
    """Average per-seed validation scores and score components into a fold-level benchmark result."""
    weights = dict(general_config["validation_score_weights"])
    component_keys = list(weights)
    scores = np.asarray(
        [float(result["validation_benchmark_score"]) for result in validation_results],
        dtype=np.float64,
    )
    components = {
        key: float(np.mean([result["validation_score_components"][key] for result in validation_results]))
        for key in component_keys
    }
    return float(scores.mean()), components, [float(scores.mean())]


def finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None
