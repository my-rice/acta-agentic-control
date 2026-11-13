from __future__ import annotations

import re
import os
from pathlib import Path
from typing import Any

UTILS_DIR = Path(__file__).resolve().parent
CAMPAIGN_ROOT = UTILS_DIR.parent
TASK_ROOT = CAMPAIGN_ROOT.parent
REPO_ROOT = TASK_ROOT
DEFAULT_CONFIG_PATH = TASK_ROOT / "config" / "qualitative_config.yaml"
CONFIG_SOURCE_DIR_KEY = "_config_source_dir"

from campaign.utils.artifacts import atomic_write_json, read_json_object
from campaign.utils.run_state import parse_run_id


# ---------------------------------------------------------------------------
# Campaign path helpers
# ---------------------------------------------------------------------------

def stored_path(value: str | Path) -> Path:
    """Resolve a path read from a record or cache; paths under the task root are stored relative to it."""
    return TASK_ROOT / value


def campaign_path(qualitative_config: dict[str, Any], path_key: str, *, script_dir: Path = TASK_ROOT) -> Path:
    """Resolve a paths.* entry, anchoring relative values at the experiment's own config directory."""
    value = Path(str(qualitative_config["paths"][path_key]))
    source_dir = qualitative_config.get(CONFIG_SOURCE_DIR_KEY)
    base_dir = Path(source_dir) if source_dir is not None else script_dir
    resolved = (value if value.is_absolute() else base_dir / value).resolve()
    artifact_root = os.environ.get("ACTA_ARTIFACT_ROOT")
    if artifact_root:
        root = Path(artifact_root).expanduser()
        if not root.is_absolute():
            raise ValueError("ACTA_ARTIFACT_ROOT must be an absolute, campaign-specific directory.")
        try:
            relative = resolved.relative_to(TASK_ROOT / "artifacts")
        except ValueError:
            pass
        else:
            return root / relative
    return resolved


def archive_fold_name(index: int) -> str:
    return f"fold_{int(index) + 1}"


def campaign_working_dir(config: dict[str, Any], *, script_dir: Path = TASK_ROOT) -> Path:
    """Resolve the working output directory."""
    return campaign_path(config, "working_dir", script_dir=script_dir).resolve()


def pending_proposal_path(config: dict[str, Any], *, script_dir: Path = TASK_ROOT) -> Path:
    """Resolve the campaign gate's pending proposal."""
    return campaign_path(config, "pending_proposal_path", script_dir=script_dir).resolve()


def goal_snapshots_dir(config: dict[str, Any], *, script_dir: Path = TASK_ROOT) -> Path:
    """Resolve durable goal history."""
    return campaign_path(config, "goal_snapshots_dir", script_dir=script_dir).resolve()


def configured_archive_folds(config: dict[str, Any]) -> tuple[str, ...]:
    """Return the archive fold names (fold_1, …) implied by the configured protocol folds."""
    return tuple(archive_fold_name(index) for index, _fold in enumerate(config["protocol"]["expected_folds"]))


def incumbent_path(incumbents_dir: str | Path, goal_version: int) -> Path:
    """Return the versioned incumbent pointer path (goal_vNNN.json) for a goal version."""
    goal_version = int(goal_version)
    if goal_version < 1:
        raise ValueError("goal_version must be positive.")
    return Path(incumbents_dir) / f"goal_v{goal_version:03d}.json"


def current_incumbent_path(incumbents_dir: str | Path) -> Path:
    return Path(incumbents_dir) / "current.json"


# ---------------------------------------------------------------------------
# Incumbent pointer helpers
# ---------------------------------------------------------------------------

def read_current_incumbent_pointer(
    qualitative_config: dict[str, Any],
    *,
    incumbents_dir: str | Path | None = None,
    required: bool = True,
) -> dict[str, Any] | None:
    """Read and validate the configured current incumbent pointer."""
    path = current_incumbent_path(
        campaign_path(qualitative_config, "incumbents_dir") if incumbents_dir is None else incumbents_dir
    )
    if not path.exists():
        if required:
            raise RuntimeError(f"Missing current incumbent pointer: {path}")
        return None
    reference = read_json_object(path)
    pointer_path = incumbent_path(path.parent, int(reference["goal_version"]))
    pointer = read_json_object(pointer_path)
    pointer = resolve_incumbent_paths(pointer, pointer_path.parent)
    validate_incumbent_pointer(pointer, expected_folds=configured_archive_folds(qualitative_config))
    return pointer


def validate_incumbent_pointer(
    payload: dict[str, Any],
    *,
    expected_folds: tuple[str, ...] | list[str] | set[str] | frozenset[str],
) -> None:
    """Validate an incumbent pointer's required keys, run id, and per-fold checkpoint entries."""
    for key in ("goal_version", "run_id", "commit", "folds"):
        if key not in payload:
            raise ValueError(f"Incumbent pointer is missing {key!r}.")
    parse_run_id(str(payload["run_id"]))
    folds = payload["folds"]
    if not isinstance(folds, dict):
        raise ValueError("Incumbent folds must be a mapping.")
    if set(folds) != set(str(fold) for fold in expected_folds):
        raise ValueError("Incumbent promotion must include exactly the configured folds.")
    for fold_name, checkpoint in folds.items():
        if not re.fullmatch(r"fold_\d+", str(fold_name)):
            raise ValueError(f"Incumbent fold name {fold_name!r} must look like fold_N.")
        if not checkpoint or not isinstance(checkpoint, str):
            raise ValueError(f"Incumbent checkpoint for {fold_name} must be a non-empty path string.")


def build_incumbent_pointer(
    *,
    run_dir: Path,
    run_id: str,
    goal_version: int,
    expected_folds: tuple[str, ...] | list[str] | set[str] | frozenset[str],
    run_state: dict[str, Any],
    require_checkpoints: bool = True,
) -> dict[str, Any]:
    """Build an incumbent pointer (goal version, commit, per-fold checkpoint paths) for an archived run.

    When require_checkpoints is set, raises if an expected fold checkpoint is missing on disk.
    """
    folds: dict[str, str] = {}
    for fold in expected_folds:
        checkpoint = run_dir / "folds" / str(fold) / "controller.eqx"
        if require_checkpoints and not checkpoint.exists():
            raise RuntimeError(f"Cannot promote candidate; missing fold checkpoint: {checkpoint}")
        folds[str(fold)] = str(checkpoint)
    return {
        "goal_version": int(goal_version),
        "run_id": str(run_id),
        "commit": str(run_state["commit"]),
        "folds": folds,
    }


def write_incumbent_pointer(
    payload: dict[str, Any],
    incumbents_dir: str | Path,
    *,
    expected_folds: tuple[str, ...] | list[str] | set[str] | frozenset[str],
) -> None:
    """Validate and atomically write an incumbent pointer and refresh current.json."""
    validate_incumbent_pointer(payload, expected_folds=expected_folds)
    incumbents_dir = Path(incumbents_dir)
    incumbents_dir.mkdir(parents=True, exist_ok=True)
    target = incumbent_path(incumbents_dir, int(payload["goal_version"]))
    stored = dict(payload)
    stored["folds"] = {fold: os.path.relpath(checkpoint, incumbents_dir) for fold, checkpoint in payload["folds"].items()}
    atomic_write_json(target, stored)
    atomic_write_json(current_incumbent_path(incumbents_dir), {"goal_version": int(payload["goal_version"])})


def resolve_incumbent_paths(payload: dict[str, Any], base: Path) -> dict[str, Any]:
    result = dict(payload)
    result["folds"] = {fold: str((base / value).resolve()) if not Path(value).is_absolute() else value
                       for fold, value in payload["folds"].items()}
    return result
