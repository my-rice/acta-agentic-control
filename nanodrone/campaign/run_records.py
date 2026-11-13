"""Run provenance, resume state, immutable archive assembly, and archive guardrails."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from campaign.utils.paths import pending_proposal_path
from model import candidate_description
from campaign.utils import (
    REPO_ROOT,
    append_run_status,
    archive_fold_name,
    campaign_path,
    evaluate_guardrails,
    local_timestamp,
    parse_run_id,
    write_guardrails_result,
    atomic_write_json,
    write_run_state,
)
from campaign.fold_runner import LEARNING_CURVES_FILENAME, TRAINING_PROGRESS_FILENAME
from src.paper_metrics import checkpoint_sha256, pool_evaluations
from campaign.utils.artifacts import read_json as load_json


SUMMARY_FILENAME = "seed_validation_summary.json"


def copy_required_file(source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(f"Missing required archive artifact: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_fold_archive(fold_result: dict[str, Any], target_fold_dir: Path, *, log_dir: Path) -> dict[str, Any]:
    checkpoint_path = Path(str(fold_result["checkpoint_path"]))
    metadata = load_json(Path(str(checkpoint_path) + ".meta.json"))
    if metadata.get("checkpoint_sha256") != checkpoint_sha256(checkpoint_path):
        raise RuntimeError("Checkpoint does not match its metadata SHA-256; refusing to archive.")
    target_checkpoint = target_fold_dir / "controller.eqx"
    copy_required_file(checkpoint_path, target_checkpoint)
    copy_required_file(Path(str(checkpoint_path) + ".meta.json"), Path(str(target_checkpoint) + ".meta.json"))
    copy_required_file(Path(str(fold_result["system_config_path"])), target_fold_dir / "system_config.json")
    copy_required_file(checkpoint_path.parent / "fold_result.json", target_fold_dir / "fold_result.json")
    copy_required_file(checkpoint_path.parent / TRAINING_PROGRESS_FILENAME, target_fold_dir / TRAINING_PROGRESS_FILENAME)
    source_learning_curve_path = checkpoint_path.parent / LEARNING_CURVES_FILENAME
    if source_learning_curve_path.exists():
        copy_required_file(source_learning_curve_path, target_fold_dir / LEARNING_CURVES_FILENAME)

    source_eval_dir = Path(str(fold_result["eval_dir"]))
    target_eval_dir = target_fold_dir / "validation_eval"
    if not source_eval_dir.is_dir():
        raise FileNotFoundError(f"Missing validation evaluation directory: {source_eval_dir}")
    shutil.copytree(source_eval_dir, target_eval_dir, dirs_exist_ok=True)

    source_log_path = log_dir / f"{fold_result['validation_name']}_train.log"
    target_log_path = target_fold_dir / "train.log"
    copy_required_file(source_log_path, target_log_path)

    manifest = {str(path.relative_to(target_fold_dir)): checkpoint_sha256(path)
                for path in sorted(target_fold_dir.rglob("*")) if path.is_file() and path.name != "sha256.json"}
    atomic_write_json(target_fold_dir / "sha256.json", manifest)

    return {
        "checkpoint_path": str(target_checkpoint),
        "eval_dir": str(target_eval_dir),
    }


def archive_candidate_run(
    *,
    run_dir: Path,
    summary: dict[str, Any],
    qualitative_config: dict[str, Any],
    general_config: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Copy a completed run's folds, candidate, summary, and goal snapshot into its immutable runs/run_NNN/ archive."""
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "candidate.json", dict(candidate))
    atomic_write_json(run_dir / SUMMARY_FILENAME, summary)

    goals_path = campaign_path(qualitative_config, "goals_path")
    copy_required_file(goals_path, run_dir / "goal_snapshot.yaml")

    log_dir = Path(str(general_config["log_dir"]))
    archived_folds = []
    for index, fold_result in enumerate(summary["folds"]):
        target_fold_dir = run_dir / "folds" / archive_fold_name(index)
        archived = _copy_fold_archive(fold_result, target_fold_dir, log_dir=log_dir)
        archived.update(
            {
                "archive_name": archive_fold_name(index),
                "timed_out": bool(fold_result.get("timed_out", False)),
            }
        )
        archived_folds.append(archived)

    # Each fold is a separate controller: one fold keeps the run-level file, several folds get one file each.
    for fold in archived_folds:
        eval_dirs = [path for path in sorted(Path(fold["eval_dir"]).glob("seed_*")) if path.is_dir()]
        paper = pool_evaluations(eval_dirs)
        if paper["checkpoint_sha256"] != checkpoint_sha256(fold["checkpoint_path"]):
            raise RuntimeError("Evaluations do not belong to the archived controller.")
        target_dir = run_dir if len(archived_folds) == 1 else Path(fold["eval_dir"]).parent
        atomic_write_json(target_dir / "paper_metrics.json", paper)

    return {
        "timed_out_folds": [
            fold["archive_name"] for fold in archived_folds if bool(fold["timed_out"])
        ],
    }


def apply_guardrails_to_archive(
    *,
    run_dir: Path,
    qualitative_config: dict[str, Any],
    prepare_config: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Evaluate guardrails on an archived run and write its guardrails.json verdict, returning both."""
    base_system_config = load_json(prepare_config["base_system_config_path"])
    result = evaluate_guardrails(
        run_dir,
        qualitative_config=qualitative_config,
        prepare_config=prepare_config,
        base_system_config=base_system_config,
    )
    path = write_guardrails_result(run_dir, result)
    return result, path


def current_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def create_initial_run_state(
    *,
    run_dir: Path,
    run_id: str,
    goal_version: int,
    commit: str,
    general_config: dict[str, Any],
    candidate: dict[str, Any],
    launch_environment: dict[str, Any],
) -> dict[str, Any]:
    """Build and persist the initial proposed run.json state for a new candidate run."""
    now = local_timestamp()
    state = {
        "run_id": run_id,
        "status": "proposed",
        "status_history": [{"status": "proposed", "at": now}],
        "goal_version": int(goal_version),
        "commit": commit,
        "candidate_description": candidate_description(candidate),
        "started_at": now,
        "updated_at": now,
        "validation_summary_path": str(run_dir / SUMMARY_FILENAME),
        "guardrail_status": None,
        "guardrails_path": None,
        "fold_time_budget_seconds": float(general_config["fold_time_budget_seconds"]),
        "launch_environment": dict(launch_environment),
        "timed_out_folds": [],
        "validation_benchmark_score_mean": None,
        "validation_mean_cost_mean": None,
        "incumbent_run": None,
    }
    write_run_state(run_dir / "run.json", state)
    return state


def validate_resume_run_state(
    *,
    run_dir: Path,
    run_id: str,
    run_state: dict[str, Any],
    qualitative_config: dict[str, Any],
    candidate: dict[str, Any],
) -> None:
    """Check that a run can be safely resumed: resumable status, matching candidate, and required archived pointers."""
    parse_run_id(run_id)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Cannot resume missing run directory: {run_dir}")
    status = str(run_state.get("status", "unknown"))
    if status not in {"proposed", "training"}:
        raise RuntimeError(f"Run {run_id} cannot be resumed from finalized status {status!r}.")
    if load_json(run_dir / "candidate.json") != candidate:
        raise RuntimeError(
            f"Run {run_id} candidate does not match the current training candidate. "
            "Restore the candidate config used for the run before resuming."
        )
    if run_id == "run_000":
        pending_path = pending_proposal_path(qualitative_config)
        if pending_path.exists():
            raise RuntimeError("Baseline resume must not consume a pending candidate proposal.")
        return
    if not run_state.get("proposal_path"):
        raise RuntimeError(f"Cannot resume candidate {run_id}: missing archived proposal_path in run.json.")
    if not run_state.get("incumbent_run"):
        raise RuntimeError(f"Cannot resume candidate {run_id}: missing incumbent_run in run.json.")


def prepare_resume_run_state(
    *,
    run_dir: Path,
    run_state: dict[str, Any],
    general_config: dict[str, Any],
    launch_environment: dict[str, Any],
) -> dict[str, Any]:
    """Mark a resumed run as training again, recording the resume count, commit, and launch environment."""
    resume_count = int(run_state.get("resume_count", 0)) + 1
    run_json_path = run_dir / "run.json"
    return append_run_status(
        run_json_path,
        run_state,
        "training",
        {
            "resume_count": resume_count,
            "last_resumed_at": local_timestamp(),
            "resume_commit": current_commit(),
            "launch_environment": dict(launch_environment),
            "fold_time_budget_seconds": float(general_config["fold_time_budget_seconds"]),
        },
        dedup=False,
        allow_overwrite=run_json_path.exists(),
    )
