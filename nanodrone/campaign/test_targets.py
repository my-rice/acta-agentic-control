"""Resolve validated archived checkpoints for final held-out evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from campaign.utils import (
    campaign_path,
    configured_archive_folds,
    incumbent_path,
    iter_run_dirs,
    metric_value,
    parse_run_id,
    read_current_incumbent_pointer,
    read_json,
    read_run_state,
    validate_incumbent_pointer,
)


@dataclass(frozen=True)
class TestFold:
    """One fold's checkpoint and system config to evaluate on held-out test seeds."""

    fold: str
    checkpoint_path: Path
    system_config_path: Path


@dataclass(frozen=True)
class TestTarget:
    """A resolved held-out test target: the run, its identity, and the per-fold checkpoints to evaluate."""

    target: str
    run_id: str
    goal_version: int
    commit: str
    output_name: str
    folds: tuple[TestFold, ...]


def _run_archive_dir(qualitative_config: dict[str, Any], run_id: str) -> Path:
    parse_run_id(run_id)
    return campaign_path(qualitative_config, "runs_dir") / run_id


def _require_existing_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{description} is not a file: {path}")


def _validate_archived_run(run_dir: Path) -> dict[str, Any]:
    run_json = run_dir / "run.json"
    _require_existing_file(run_json, "run state")
    state = read_run_state(run_json)
    if str(state.get("run_id", run_dir.name)) != run_dir.name:
        raise ValueError(f"Run state ID does not match archive directory: {run_json}")
    if str(state.get("status")) not in {"evaluated", "decided", "baseline_feedback_recorded"}:
        raise RuntimeError(f"Run {run_dir.name} must be evaluated or have a completed decision before held-out testing.")
    if str(state.get("guardrail_status")) != "pass":
        raise RuntimeError(f"Run {run_dir.name} must pass guardrails before held-out testing.")
    return state


def _run_goal_version(state: dict[str, Any], run_id: str) -> int:
    if "goal_version" not in state:
        raise ValueError(f"Run {run_id} is missing goal_version.")
    goal_version = int(state["goal_version"])
    if goal_version < 1:
        raise ValueError(f"Run {run_id} has invalid goal_version {goal_version}.")
    return goal_version


def _folds_from_run_archive(run_dir: Path, qualitative_config: dict[str, Any]) -> tuple[TestFold, ...]:
    folds: list[TestFold] = []
    for fold in configured_archive_folds(qualitative_config):
        fold_dir = run_dir / "folds" / fold
        checkpoint_path = fold_dir / "controller.eqx"
        system_config_path = fold_dir / "system_config.json"
        _require_existing_file(checkpoint_path, f"{fold} checkpoint")
        _require_existing_file(system_config_path, f"{fold} system config")
        folds.append(TestFold(fold=fold, checkpoint_path=checkpoint_path, system_config_path=system_config_path))
    return tuple(folds)


def _folds_from_incumbent_pointer(pointer: dict[str, Any], qualitative_config: dict[str, Any]) -> tuple[TestFold, ...]:
    expected_folds = configured_archive_folds(qualitative_config)
    validate_incumbent_pointer(pointer, expected_folds=expected_folds)
    folds: list[TestFold] = []
    for fold in expected_folds:
        checkpoint_path = Path(str(pointer["folds"][fold]))
        system_config_path = checkpoint_path.parent / "system_config.json"
        _require_existing_file(checkpoint_path, f"{fold} incumbent checkpoint")
        _require_existing_file(system_config_path, f"{fold} incumbent system config")
        folds.append(TestFold(fold=fold, checkpoint_path=checkpoint_path, system_config_path=system_config_path))
    return tuple(folds)


def _current_goal_version_from_incumbent(incumbents_dir: Path, qualitative_config: dict[str, Any]) -> int:
    pointer = read_current_incumbent_pointer(
        qualitative_config,
        incumbents_dir=incumbents_dir,
    )
    return int(pointer["goal_version"])


def resolve_incumbent_target(
    qualitative_config: dict[str, Any],
    *,
    goal_version: int | None,
) -> TestTarget:
    """Resolve the current (or a specific goal version's) incumbent into a held-out test target."""
    incumbents_dir = campaign_path(qualitative_config, "incumbents_dir")
    if goal_version is None:
        pointer = read_current_incumbent_pointer(
            qualitative_config,
            incumbents_dir=incumbents_dir,
        )
    else:
        pointer_path = incumbent_path(incumbents_dir, int(goal_version))
        _require_existing_file(pointer_path, "incumbent pointer")
        from campaign.utils.paths import resolve_incumbent_paths
        pointer = resolve_incumbent_paths(read_json(pointer_path), pointer_path.parent)
        validate_incumbent_pointer(pointer, expected_folds=configured_archive_folds(qualitative_config))
    resolved_goal_version = int(pointer["goal_version"])
    run_id = str(pointer["run_id"])
    _validate_archived_run(_run_archive_dir(qualitative_config, run_id))
    return TestTarget(
        target="incumbent",
        run_id=run_id,
        goal_version=resolved_goal_version,
        commit=str(pointer.get("commit", "unknown")),
        output_name=f"incumbent_goal_v{resolved_goal_version:03d}_{run_id}",
        folds=_folds_from_incumbent_pointer(pointer, qualitative_config),
    )


def resolve_specific_run_target(
    qualitative_config: dict[str, Any],
    *,
    run_id: str,
    goal_version: int | None,
) -> TestTarget:
    """Resolve a named archived run into a held-out test target, checking any requested goal version matches."""
    run_dir = _run_archive_dir(qualitative_config, run_id)
    state = _validate_archived_run(run_dir)
    resolved_goal_version = _run_goal_version(state, run_id)
    if goal_version is not None and int(goal_version) != resolved_goal_version:
        raise RuntimeError(
            f"Requested goal version {int(goal_version)} does not match {run_id} goal version {resolved_goal_version}."
        )
    return TestTarget(
        target="specific_run",
        run_id=run_id,
        goal_version=resolved_goal_version,
        commit=str(state.get("commit", "unknown")),
        output_name=f"specific_run_{run_id}",
        folds=_folds_from_run_archive(run_dir, qualitative_config),
    )


def resolve_best_by_benchmark_target(
    qualitative_config: dict[str, Any],
    *,
    goal_version: int | None,
) -> TestTarget:
    """Resolve the lowest-validation-benchmark-score passing run for a goal version (a diagnostic, not a selection rule)."""
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    incumbents_dir = campaign_path(qualitative_config, "incumbents_dir")
    resolved_goal_version = (
        _current_goal_version_from_incumbent(incumbents_dir, qualitative_config)
        if goal_version is None
        else int(goal_version)
    )
    candidates: list[tuple[float, int, Path, dict[str, Any]]] = []
    for run_dir in iter_run_dirs(runs_dir):
        try:
            state = _validate_archived_run(run_dir)
        except (FileNotFoundError, RuntimeError, ValueError):
            continue
        try:
            run_goal_version = _run_goal_version(state, run_dir.name)
        except ValueError:
            continue
        if run_goal_version != resolved_goal_version:
            continue
        score = metric_value(state, "validation_benchmark_score_mean", default=np.nan)
        if np.isfinite(score):
            candidates.append((float(score), parse_run_id(run_dir.name), run_dir, state))
    if not candidates:
        raise RuntimeError(f"No evaluated passing runs with finite validation benchmark score for goal_v{resolved_goal_version:03d}.")
    score, _index, run_dir, state = min(candidates, key=lambda item: (item[0], item[1]))
    run_id = run_dir.name
    return TestTarget(
        target="best_by_benchmark",
        run_id=run_id,
        goal_version=resolved_goal_version,
        commit=str(state.get("commit", "unknown")),
        output_name=f"best_by_benchmark_goal_v{resolved_goal_version:03d}_{run_id}",
        folds=_folds_from_run_archive(run_dir, qualitative_config),
    )


def resolve_test_target(
    *,
    target: str,
    qualitative_config: dict[str, Any],
    goal_version: int | None = None,
    run_id: str | None = None,
) -> TestTarget:
    """Dispatch to the incumbent, best-by-benchmark, or specific-run target resolver."""
    if target == "incumbent":
        return resolve_incumbent_target(qualitative_config, goal_version=goal_version)
    if target == "best_by_benchmark":
        return resolve_best_by_benchmark_target(qualitative_config, goal_version=goal_version)
    if target == "specific_run":
        if run_id is None:
            raise ValueError("--target specific_run requires --run-id.")
        return resolve_specific_run_target(qualitative_config, run_id=run_id, goal_version=goal_version)
    raise ValueError(f"Unknown held-out test target: {target}")
