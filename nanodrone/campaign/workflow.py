from __future__ import annotations

from campaign.utils import records as _records

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import model
from campaign.utils.paths import campaign_working_dir, pending_proposal_path
from campaign.utils import (
    TASK_ROOT,
    atomic_write_text,
    atomic_write_json,
    assert_configured_paths_are_not_test_outputs,
    current_goal_version,
    load_campaign_context,
    load_goals,
    local_timestamp,
    next_run_id,
    parse_run_id,
    read_json_object,
    read_current_incumbent_pointer,
    read_run_state,
    resolve_cli_config_path,
    append_run_status,
    iter_run_dirs,
)


SCRIPT_DIR = TASK_ROOT
CANONICAL_TRAIN_COMMAND = (
    "env XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 "
    "UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py"
)
REQUIRED_PROPOSAL_SECTIONS = (
    "behavioral issue",
    "relevant feedback",
    "hypothesis",
    "candidate change",
    "expected visible effect",
    "expected diagnostics",
    "possible regressions",
)


# ---------------------------------------------------------------------------
# Campaign state helpers
# ---------------------------------------------------------------------------

def _load_campaign(config_path: str | Path | None = None) -> dict[str, Any]:
    context = load_campaign_context(config_path, path_keys=("goals_path", "runs_dir", "incumbents_dir"))
    qualitative_config = context["qualitative_config"]
    assert_configured_paths_are_not_test_outputs(qualitative_config)
    goals = load_goals(context["goals_path"])
    config_path_value = Path(str(context["config_path"]))
    return {
        "qualitative_config": qualitative_config,
        "goals": goals,
        "runs_dir": context["runs_dir"],
        "incumbents_dir": context["incumbents_dir"],
        "config_path": str(config_path_value),
        "pending_proposal_path": pending_proposal_path(qualitative_config),
        "working_dir": campaign_working_dir(qualitative_config),
    }


def _run_state_or_minimal(run_dir: Path) -> dict[str, Any]:
    run_json = run_dir / "run.json"
    if not run_json.exists():
        return {"run_id": run_dir.name, "status": "missing_run_state"}
    payload = read_run_state(run_json)
    payload.setdefault("run_id", run_dir.name)
    return payload


def list_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Return the minimal run state for every archived run, ordered by run index."""
    return [_run_state_or_minimal(run_dir) for run_dir in iter_run_dirs(runs_dir)]


def find_blockers(runs_dir: Path) -> list[dict[str, str]]:
    """Scan archived runs for human-boundary blockers (incomplete/invalid runs, awaiting feedback, unresolved goal change, etc.)."""
    blockers: list[dict[str, str]] = []
    for run_dir in iter_run_dirs(runs_dir):
        state = _run_state_or_minimal(run_dir)
        run_id = str(state["run_id"])
        status = str(state.get("status", "unknown"))
        if state.get("current_feedback_id") and (not _records.feedback_record(run_dir).is_file() or not _records.raw_feedback_record(run_dir).is_file()):
            blockers.append({"run_id": run_id, "reason": "missing_current_feedback_record"})
        if state.get("current_decision_feedback_id") and not _records.decision_record(run_dir).is_file():
            blockers.append({"run_id": run_id, "reason": "missing_current_decision_record"})
        if state.get("review_frozen") and any(not (_records.review_directory(run_dir) / name).is_file() for name in ("manifest.json", "selection.json", "report.md")):
            blockers.append({"run_id": run_id, "reason": "missing_presented_review_record"})
        if status in {"proposed", "training", "missing_run_state"} and not (run_dir / "recovery.json").exists():
            blockers.append({"run_id": run_id, "reason": f"incomplete_run:{status}"})
        if status == "awaiting_feedback":
            blockers.append({"run_id": run_id, "reason": "awaiting_feedback"})
        if status == "awaiting_more_evidence":
            blockers.append({"run_id": run_id, "reason": "awaiting_more_evidence"})
        if run_id == "run_000" and (run_dir / "baseline_feedback_prompt.md").exists() and not (_records.feedback_record(run_dir)).exists():
            blockers.append({"run_id": run_id, "reason": "baseline_feedback_required"})
        if run_id != "run_000" and (_records.feedback_record(run_dir)).exists() and not (_records.decision_record(run_dir)).exists():
            blockers.append({"run_id": run_id, "reason": "feedback_without_decision"})
        decision_path = _records.decision_record(run_dir)
        if decision_path.exists():
            decision = read_json_object(decision_path)
            if decision.get("goal_changed") is True and not (run_dir / "goal_update.json").exists():
                blockers.append({"run_id": run_id, "reason": "unresolved_goal_change"})
        if status == "invalid" and not (run_dir / "recovery.json").exists():
            blockers.append({"run_id": run_id, "reason": "invalid_run_requires_human_retry_decision"})
    return blockers


# ---------------------------------------------------------------------------
# Proposal metadata helpers
# ---------------------------------------------------------------------------

def validate_proposal_text(text: str) -> None:
    """Check that a candidate proposal contains every required section heading."""
    missing = []
    for section in REQUIRED_PROPOSAL_SECTIONS:
        escaped = re.escape(section).replace("\\ ", r"\s+")
        if re.search(rf"^\s*#+\s*{escaped}\s*$", text, re.IGNORECASE | re.MULTILINE) is None:
            missing.append(section)
    if missing:
        raise ValueError(f"Proposal is missing required sections: {missing}")


def pending_proposal_metadata(text: str) -> dict[str, str]:
    """Extract the intended run id, goal version, and incumbent run from a pending proposal's header."""
    metadata: dict[str, str] = {}
    for key in ("intended_run_id", "goal_version", "incumbent_run"):
        match = re.search(rf"^-\s*{key}:\s*(.+?)\s*$", text, re.MULTILINE)
        if match is None:
            raise ValueError(f"Pending proposal is missing {key!r} metadata.")
        metadata[key] = match.group(1)
    return metadata


def _pending_header(*, run_id: str, goal_version: int, incumbent_run: str) -> str:
    return "\n".join(
        [
            "# Pending Candidate Proposal",
            "",
            f"- intended_run_id: {run_id}",
            f"- goal_version: {int(goal_version)}",
            f"- incumbent_run: {incumbent_run}",
            f"- created_at: {local_timestamp()}",
            "",
        ]
    )


# ---------------------------------------------------------------------------
# Status and next-command helpers
# ---------------------------------------------------------------------------

def baseline_training_guide() -> dict[str, Any]:
    """Return the fixed sequence of commands for bootstrapping the baseline run_000."""
    return {
        "status": "baseline_guide",
        "baseline_run": "run_000",
        "note": "Baseline training skips candidate proposals and python -m campaign.workflow --post-train.",
        "commands": [
            "python -m campaign.initialize_baseline --check-ready",
            CANONICAL_TRAIN_COMMAND,
            "python -m campaign.initialize_baseline --promote-run run_000",
            "python -m campaign.evidence.review --baseline-run run_000 --select-only",
            "python -m campaign.evidence.review --baseline-run run_000 --package-review",
            "python -m campaign.evidence.review --baseline-run run_000 --package-videos",
            "python -m campaign.feedback.feedback --baseline-run run_000 --print-prompt",
        ],
    }


def _next_command_for_state(status: dict[str, Any]) -> str:
    baseline = status.get("baseline")
    if isinstance(baseline, dict):
        if baseline.get("needs_initialization"):
            return "python -m campaign.initialize_baseline --check-ready"
        if baseline.get("needs_promotion"):
            return "python -m campaign.initialize_baseline --promote-run run_000"
        if baseline.get("needs_evidence_selection"):
            return "python -m campaign.evidence.review --baseline-run run_000 --select-only"
        if baseline.get("needs_evidence_package"):
            return "python -m campaign.evidence.review --baseline-run run_000 --package-review"
        if baseline.get("needs_video_package"):
            return "python -m campaign.evidence.review --baseline-run run_000 --package-videos"
        if baseline.get("needs_feedback"):
            return "Stop and ask the human for baseline feedback using python -m campaign.feedback.feedback --baseline-run run_000 --print-prompt, then store it with python -m campaign.feedback.feedback --baseline-run run_000 --raw-feedback-file <baseline_raw.md> --structured-feedback-file <baseline.json>."
    if status["blockers"]:
        for blocker in status["blockers"]:
            reason = str(blocker.get("reason", ""))
            if reason.startswith("incomplete_run:"):
                run_id = str(blocker.get("run_id"))
                return (
                    "UV_PROJECT_ENVIRONMENT=.venv-gpu uv run --locked --extra cuda12 python train.py "
                    f"--config {shlex.quote(str(status['config_path']))} --resume-run {run_id}"
                )
        return "Resolve listed blockers before preparing another candidate."
    if status["pending_proposal"]:
        return "python -m campaign.workflow --preflight-train"
    latest = status["latest_run"]
    if latest is not None:
        run_id = latest["run_id"]
        if latest.get("status") == "evaluated" and run_id != status.get("incumbent_run"):
            if not latest.get("proposal_path") or str(latest.get("incumbent_run")) != str(status.get("incumbent_run")):
                return f"Run {run_id} is missing proposal/incumbent review metadata; use --post-train if possible, otherwise stop."
            return f"python -m campaign.workflow --preflight-review {run_id}"
        if latest.get("status") == "invalid":
            return f"Stop and inspect guardrails for {run_id}; ask human before retry."
    draft = shlex.quote(str(Path(status["proposal_draft_dir"]) / "proposal.md"))
    return (
        f"Prepare a candidate proposal at {draft}, then run "
        f"python -m campaign.workflow --prepare-candidate --proposal-file {draft}"
    )


def campaign_status(config_path: str | Path | None = None) -> dict[str, Any]:
    """Summarize campaign state (incumbent, runs, blockers, baseline progress) and the next safe command."""
    campaign = _load_campaign(config_path)
    runs = list_runs(campaign["runs_dir"])
    incumbent = read_current_incumbent_pointer(
        campaign["qualitative_config"],
        incumbents_dir=campaign["incumbents_dir"],
        required=False,
    )
    baseline_run_dir = campaign["runs_dir"] / "run_000"
    baseline_state = _run_state_or_minimal(baseline_run_dir) if baseline_run_dir.exists() else None
    baseline_evidence_dir = _records.review_directory(baseline_run_dir)
    baseline_manifest_path = baseline_evidence_dir / "manifest.json"
    baseline_selection_path = baseline_evidence_dir / "selection.json"
    baseline_report_path = baseline_evidence_dir / "report.md"
    baseline_feedback_path = _records.feedback_record(baseline_run_dir)
    baseline_videos_required = bool(campaign["qualitative_config"].get("videos", {}).get("enabled", False))
    baseline_video_complete = False
    if baseline_manifest_path.exists():
        manifest = read_json_object(baseline_manifest_path)
        baseline_video_complete = manifest.get("video_package", {}).get("status") == "complete"
    baseline_promoted = incumbent is not None and str(incumbent["run_id"]) == "run_000"
    baseline_ready_for_promotion = (
        baseline_state is not None
        and str(baseline_state.get("status")) == "evaluated"
        and str(baseline_state.get("guardrail_status")) == "pass"
    )
    blockers = find_blockers(campaign["runs_dir"])
    incumbent_validation = None
    if incumbent is not None:
        try:
            _validate_campaign_incumbent(campaign, incumbent)
        except RuntimeError as exc:
            incumbent_validation = {"status": "invalid", "message": str(exc)}
            blockers.append(
                {
                    "run_id": str(incumbent.get("run_id", "unknown")),
                    "reason": "invalid_incumbent",
                    "message": str(exc),
                }
            )
        else:
            incumbent_validation = {"status": "pass"}
    status = {
        "config_path": campaign["config_path"],
        "goal_version": current_goal_version(campaign["goals"]),
        "incumbent_run": None if incumbent is None else str(incumbent["run_id"]),
        "incumbent_validation": incumbent_validation,
        "next_run_id": next_run_id(campaign["runs_dir"]),
        "latest_run": None if not runs else runs[-1],
        "runs": runs[-5:],
        "pending_proposal": campaign["pending_proposal_path"].exists(),
        "pending_proposal_path": str(campaign["pending_proposal_path"]),
        "working_dir": str(campaign["working_dir"]),
        "proposal_draft_dir": str(campaign["working_dir"]),
        "blockers": blockers,
        "baseline": {
            "run_exists": baseline_state is not None,
            "promoted": baseline_promoted,
            "evidence_selection_path": str(baseline_selection_path),
            "evidence_manifest_path": str(baseline_manifest_path),
            "evidence_report_path": str(baseline_report_path),
            "evidence_selection_exists": baseline_selection_path.exists(),
            "evidence_manifest_exists": baseline_manifest_path.exists(),
            "evidence_report_exists": baseline_report_path.exists(),
            "feedback_exists": baseline_feedback_path.exists(),
            "video_package_complete": baseline_video_complete,
            "needs_initialization": baseline_state is None and incumbent is None,
            "needs_promotion": baseline_ready_for_promotion and incumbent is None,
            "needs_evidence_selection": baseline_promoted and not baseline_feedback_path.exists() and not baseline_selection_path.exists(),
            "needs_evidence_package": baseline_promoted and not baseline_feedback_path.exists() and baseline_selection_path.exists() and not baseline_manifest_path.exists(),
            "needs_video_package": baseline_promoted and not baseline_feedback_path.exists() and baseline_manifest_path.exists() and baseline_videos_required and not baseline_video_complete,
            "needs_feedback": baseline_promoted and baseline_manifest_path.exists() and (not baseline_videos_required or baseline_video_complete) and not baseline_feedback_path.exists(),
        },
    }
    status["next_safe_command"] = _next_command_for_state(status)
    return status


# ---------------------------------------------------------------------------
# Campaign validation helpers
# ---------------------------------------------------------------------------

def _require_no_blockers(runs_dir: Path) -> None:
    blockers = find_blockers(runs_dir)
    if blockers:
        raise RuntimeError("Cannot continue candidate workflow with unresolved blockers: " + json.dumps(blockers))


def _parse_goal_version(value: Any, *, context: str) -> int:
    try:
        goal_version = int(value)
    except (TypeError, ValueError):
        raise RuntimeError(f"{context} goal_version is missing or invalid.") from None
    if goal_version < 1:
        raise RuntimeError(f"{context} goal_version must be positive.")
    return goal_version


def _validate_campaign_incumbent(campaign: dict[str, Any], incumbent: dict[str, Any]) -> None:
    run_id = str(incumbent["run_id"])
    run_path = campaign["runs_dir"] / run_id / "run.json"
    if not run_path.exists():
        raise RuntimeError(f"Current incumbent has no archived run state: {run_path}")
    state = read_run_state(run_path)
    goal_version = current_goal_version(campaign["goals"])
    incumbent_goal_version = _parse_goal_version(incumbent.get("goal_version"), context="Current incumbent pointer")
    archived_goal_version = _parse_goal_version(state.get("goal_version"), context="Archived incumbent run")
    if incumbent_goal_version != goal_version:
        raise RuntimeError("Current incumbent pointer goal_version does not match goals.yaml.")
    if archived_goal_version > goal_version:
        raise RuntimeError("Archived incumbent run goal_version is newer than goals.yaml.")


# ---------------------------------------------------------------------------
# Candidate preparation and training gates
# ---------------------------------------------------------------------------

def prepare_candidate(
    *,
    proposal_file: str | Path,
    config_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Validate a candidate proposal and write the pending_proposal.md that gates the next training run."""
    campaign = _load_campaign(config_path)
    _require_no_blockers(campaign["runs_dir"])
    incumbent = read_current_incumbent_pointer(
        campaign["qualitative_config"],
        incumbents_dir=campaign["incumbents_dir"],
        required=False,
    )
    if incumbent is None:
        raise RuntimeError("Cannot prepare a candidate without current incumbent.")
    _validate_campaign_incumbent(campaign, incumbent)
    proposal_text = Path(proposal_file).read_text(encoding="utf-8")
    validate_proposal_text(proposal_text)
    run_id = next_run_id(campaign["runs_dir"])
    header = _pending_header(
        run_id=run_id,
        goal_version=current_goal_version(campaign["goals"]),
        incumbent_run=str(incumbent["run_id"]),
    )
    pending_text = header + proposal_text.rstrip() + "\n"
    pending_path = campaign["pending_proposal_path"]
    if pending_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing workflow artifact: {pending_path}")
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path.write_text(pending_text, encoding="utf-8")
    return {
        "status": "prepared",
        "pending_proposal_path": str(campaign["pending_proposal_path"]),
        "intended_run_id": run_id,
        "goal_version": current_goal_version(campaign["goals"]),
        "incumbent_run": str(incumbent["run_id"]),
        "next_safe_command": "python -m campaign.workflow --preflight-train",
    }


# ---------------------------------------------------------------------------
# Git preflight helpers
# ---------------------------------------------------------------------------

def _git_root() -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=SCRIPT_DIR,
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    return Path(result.stdout.strip()).resolve()


def candidate_tunable_files(config_path: str | Path) -> tuple[str, str]:
    """Resolve exact candidate paths in the task's enclosing Git repository."""
    root = _git_root()
    candidate = model.candidate_config_path(config_path).resolve()
    targets = ((SCRIPT_DIR / "train.py").resolve(), candidate)
    try:
        paths = tuple(path.relative_to(root).as_posix() for path in targets)
    except ValueError as exc:
        raise RuntimeError(f"Candidate configuration must be inside the task's Git repository: {candidate}") from exc
    candidate_root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=candidate.parent,
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if Path(candidate_root.stdout.strip()).resolve() != root:
        raise RuntimeError(f"Candidate configuration belongs to a different Git repository: {candidate}")
    return paths


def git_status_porcelain(tunable_files: tuple[str, ...]) -> str:
    """Return git status --porcelain output restricted to the tunable candidate source files."""
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "--no-renames", "-z", "--", *tunable_files],
        cwd=_git_root(),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return "\n".join(entry[:3] + json.dumps(entry[3:]) for entry in result.stdout.split("\0") if entry)


def dirty_candidate_files(status_text: str, tunable_files: tuple[str, ...]) -> list[str]:
    """Return the tunable candidate files that have uncommitted changes in the given git status output."""
    dirty = []
    for line in status_text.splitlines():
        if not line.strip():
            continue
        path = line[3:]
        if path.startswith('"'):
            path = json.loads(path)
        if path in tunable_files:
            dirty.append(path)
    return dirty


# ---------------------------------------------------------------------------
# Training context and recovery helpers
# ---------------------------------------------------------------------------

def require_committed_candidate_files(config_path: str | Path) -> None:
    """Raise if train.py or the candidate config has uncommitted changes."""
    tunable_files = candidate_tunable_files(config_path)
    dirty = dirty_candidate_files(git_status_porcelain(tunable_files), tunable_files)
    if dirty:
        raise RuntimeError("Candidate source files have uncommitted changes: " + ", ".join(dirty))


def preflight_train(
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the pending proposal still matches the current run id, goal version, and incumbent, and that the candidate files are committed, before training."""
    campaign = _load_campaign(config_path)
    _require_no_blockers(campaign["runs_dir"])
    if not campaign["pending_proposal_path"].exists():
        raise RuntimeError("Missing pending_proposal.md. Run --prepare-candidate first.")
    incumbent = read_current_incumbent_pointer(
        campaign["qualitative_config"],
        incumbents_dir=campaign["incumbents_dir"],
        required=False,
    )
    if incumbent is None:
        raise RuntimeError("Cannot train without current incumbent.")
    metadata = pending_proposal_metadata(campaign["pending_proposal_path"].read_text(encoding="utf-8"))
    _validate_campaign_incumbent(campaign, incumbent)
    if metadata["intended_run_id"] != next_run_id(campaign["runs_dir"]):
        raise RuntimeError("Pending proposal intended_run_id no longer matches the next run ID.")
    if int(metadata["goal_version"]) != current_goal_version(campaign["goals"]):
        raise RuntimeError("Pending proposal goal_version no longer matches goals.yaml.")
    if metadata["incumbent_run"] != str(incumbent["run_id"]):
        raise RuntimeError("Pending proposal incumbent no longer matches the current incumbent.")
    require_committed_candidate_files(campaign["config_path"])
    return {
        "status": "ready",
        "next_safe_command": CANONICAL_TRAIN_COMMAND,
    }


def training_context(
    *,
    run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and return the proposal/incumbent context consumed by train.py."""

    campaign = _load_campaign(config_path)
    if run_id == "run_000":
        if read_current_incumbent_pointer(
            campaign["qualitative_config"],
            incumbents_dir=campaign["incumbents_dir"],
            required=False,
        ) is not None:
            raise RuntimeError("Cannot train baseline while an incumbent already exists.")
        if next_run_id(campaign["runs_dir"]) != "run_000":
            raise RuntimeError("Baseline campaign must start at run_000.")
        if campaign["pending_proposal_path"].exists():
            raise RuntimeError("Baseline training must not consume a candidate proposal.")
        return {"run_id": run_id, "incumbent_run": None, "proposal_text": None}

    preflight_train(config_path=config_path)
    text = campaign["pending_proposal_path"].read_text(encoding="utf-8")
    metadata = pending_proposal_metadata(text)
    if metadata["intended_run_id"] != run_id:
        raise RuntimeError("Pending proposal does not belong to the run train.py is about to create.")
    return {
        "run_id": run_id,
        "incumbent_run": metadata["incumbent_run"],
        "proposal_text": text,
        "pending_proposal_path": campaign["pending_proposal_path"],
    }


def resolve_run(
    *,
    run_id: str,
    action: str,
    reason_file: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Record a human retry/abandon decision for an invalid or interrupted run, clearing its blocker."""
    if action not in {"retry", "abandon"}:
        raise ValueError("Recovery action must be retry or abandon.")
    campaign = _load_campaign(config_path)
    run_dir = campaign["runs_dir"] / run_id
    state = _run_state_or_minimal(run_dir)
    status = str(state.get("status"))
    reason = Path(reason_file).read_text(encoding="utf-8").strip()
    if not reason:
        raise ValueError("Recovery reason must not be empty.")
    target = run_dir / "recovery.json"
    if target.exists():
        existing = read_json_object(target)
        if str(existing.get("action")) == action and str(existing.get("reason")) == reason:
            return {"status": "already_resolved", "recovery": existing}
        raise FileExistsError(f"Run already has a different recovery decision: {target}")
    if status not in {"invalid", "proposed", "training", "missing_run_state"}:
        raise RuntimeError(f"Run {run_id} is not invalid or incomplete; status={status}.")
    payload = {
        "run_id": run_id,
        "previous_status": status,
        "action": action,
        "reason": reason,
        "created_at": local_timestamp(),
    }
    atomic_write_json(target, payload)
    pending = campaign["pending_proposal_path"]
    if pending.exists():
        pending_text = pending.read_text(encoding="utf-8")
        try:
            belongs_to_run = pending_proposal_metadata(pending_text)["intended_run_id"] == run_id
        except ValueError:
            belongs_to_run = False
        if belongs_to_run:
            atomic_write_text(run_dir / "recovery_proposal.md", pending_text)
            pending.unlink()
    if (run_dir / "run.json").exists():
        append_run_status(run_dir / "run.json", state, "recovered", {"recovery": payload})
    return {
        "status": "resolved",
        "recovery": payload,
        "next_safe_command": "Prepare a revised candidate proposal before retrying." if action == "retry" else "Run python -m campaign.workflow --status.",
    }


# ---------------------------------------------------------------------------
# Review gate helpers
# ---------------------------------------------------------------------------

def _review_commands(run_id: str, qualitative_config: dict[str, Any]) -> list[str]:
    commands = [
        f"python -m campaign.evidence.review --candidate-run {run_id} --select-only",
        f"python -m campaign.evidence.review --candidate-run {run_id} --package-review",
    ]
    if bool(qualitative_config.get("videos", {}).get("enabled", False)):
        commands.append(
            f"python -m campaign.evidence.review --candidate-run {run_id} --package-videos"
        )
    return commands


def post_train(
    *,
    run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Archive a trained run's proposal and report readiness for review, or stop if guardrails marked it invalid."""
    parse_run_id(run_id)
    if run_id == "run_000":
        guide = baseline_training_guide()
        raise RuntimeError(
            "Baseline run_000 does not use python -m campaign.workflow --post-train. "
            "Quick baseline guide: "
            + " -> ".join(guide["commands"][:3])
            + "."
        )
    campaign = _load_campaign(config_path)
    pending = campaign["pending_proposal_path"]
    proposal_target = campaign["runs_dir"] / run_id / "proposal.md"
    if not pending.exists() and not proposal_target.exists():
        raise RuntimeError("Missing archived proposal.md and pending_proposal.md.")
    incumbent = read_current_incumbent_pointer(
        campaign["qualitative_config"],
        incumbents_dir=campaign["incumbents_dir"],
        required=False,
    )
    if incumbent is None:
        raise RuntimeError("Cannot attach a candidate proposal without current incumbent.")
    run_dir = campaign["runs_dir"] / run_id
    run_json = run_dir / "run.json"
    if not run_json.exists():
        raise RuntimeError(f"Missing run archive: {run_json}")
    if not proposal_target.exists():
        proposal_target.write_text(pending.read_text(encoding="utf-8"), encoding="utf-8")
    if pending.exists():
        pending.unlink()
    state = read_run_state(run_json)
    status = str(state.get("status"))
    state = append_run_status(
        run_json,
        state,
        status,
        {
            "proposal_path": str(proposal_target),
            "incumbent_run": str(incumbent["run_id"]),
        },
    )
    if status == "invalid":
        guardrails_path = run_dir / "guardrails.json"
        guardrails = read_json_object(guardrails_path) if guardrails_path.exists() else {}
        return {
            "status": "stopped_invalid",
            "run_id": run_id,
            "proposal_path": str(proposal_target),
            "guardrails": guardrails,
            "next_safe_command": f"Stop and ask the human whether to retry after inspecting {guardrails_path}.",
        }
    if status != "evaluated" or str(state.get("guardrail_status")) != "pass":
        raise RuntimeError("Run must be evaluated with passing guardrails before review.")
    return {
        "status": "ready_for_review",
        "run_id": run_id,
        "proposal_path": str(proposal_target),
        "next_safe_commands": _review_commands(run_id, campaign["qualitative_config"]),
    }


def preflight_review(*, run_id: str, config_path: str | Path | None = None) -> dict[str, Any]:
    """Check a candidate run is a valid, evaluated, guardrail-passing peer of the current incumbent before review, and print the review commands."""
    parse_run_id(run_id)
    campaign = _load_campaign(config_path)
    incumbent = read_current_incumbent_pointer(
        campaign["qualitative_config"],
        incumbents_dir=campaign["incumbents_dir"],
        required=False,
    )
    if incumbent is None:
        raise RuntimeError("Cannot review without current incumbent.")
    _validate_campaign_incumbent(campaign, incumbent)
    if str(incumbent["run_id"]) == run_id:
        raise RuntimeError("Cannot review the current incumbent as a candidate.")
    run_dir = campaign["runs_dir"] / run_id
    state = read_run_state(run_dir / "run.json")
    blockers = [item for item in find_blockers(campaign["runs_dir"]) if item["run_id"] != run_id]
    if blockers:
        raise RuntimeError("Cannot review with unresolved campaign blockers: " + json.dumps(blockers))
    if not (run_dir / "proposal.md").exists():
        raise RuntimeError("Candidate run must have archived proposal.md before review.")
    if str(state.get("status")) != "evaluated":
        raise RuntimeError("Candidate run must be evaluated before review.")
    if str(state.get("guardrail_status")) != "pass":
        raise RuntimeError("Candidate run must pass guardrails before review.")
    if str(state.get("incumbent_run")) != str(incumbent["run_id"]):
        raise RuntimeError("Candidate run does not match the current incumbent.")
    if int(state.get("goal_version", -1)) != current_goal_version(campaign["goals"]):
        raise RuntimeError("Candidate run goal version no longer matches goals.yaml.")
    return {"status": "ready", "run_id": run_id, "next_safe_commands": _review_commands(run_id, campaign["qualitative_config"])}


def mark_awaiting_feedback(*, run_id: str, config_path: str | Path | None = None) -> dict[str, Any]:
    """Verify the review package (and any required videos) is complete, then mark the run awaiting_feedback and stop."""
    parse_run_id(run_id)
    campaign = _load_campaign(config_path)
    run_dir = campaign["runs_dir"] / run_id
    run_json = run_dir / "run.json"
    manifest_path = _records.review_directory(run_dir) / "manifest.json"
    report_path = _records.review_directory(run_dir) / "report.md"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing review manifest: {manifest_path}")
    if not report_path.exists():
        raise RuntimeError(f"Missing review report: {report_path}")
    manifest = read_json_object(manifest_path)
    if bool(campaign["qualitative_config"].get("videos", {}).get("enabled", False)):
        if manifest.get("video_package", {}).get("status") != "complete":
            raise RuntimeError(
                "Configured video evidence is missing or incomplete. "
                f"Run python -m campaign.evidence.review --candidate-run {run_id} --package-videos before marking awaiting_feedback."
            )
    state = read_run_state(run_json)
    if str(state.get("status")) == "awaiting_feedback":
        return {
            "status": "awaiting_feedback",
            "run_id": run_id,
            "next_safe_command": f"Stop and ask the human for feedback using python -m campaign.feedback.feedback --candidate-run {run_id} --print-prompt.",
        }
    if str(state.get("status")) != "evaluated":
        raise RuntimeError("Run must be evaluated before marking awaiting_feedback.")
    preflight_review(run_id=run_id, config_path=config_path)
    if str(manifest.get("candidate_run")) != run_id:
        raise RuntimeError("Review manifest candidate does not match the run.")
    if int(manifest.get("goal_version", -1)) != int(state.get("goal_version", -2)):
        raise RuntimeError("Review manifest goal version does not match run.json.")
    if str(manifest.get("incumbent_run")) != str(state.get("incumbent_run")):
        raise RuntimeError("Review manifest incumbent does not match run.json.")
    _records.freeze_review(run_dir)
    state["review_frozen"] = True
    append_run_status(
        run_json,
        state,
        "awaiting_feedback",
        {
            "review_manifest_path": str(manifest_path),
            "review_report_path": str(report_path),
            "review_revision": str(manifest["review_revision"]),
        },
    )
    return {
        "status": "awaiting_feedback",
        "run_id": run_id,
        "next_safe_command": f"Stop and ask the human for feedback using python -m campaign.feedback.feedback --candidate-run {run_id} --print-prompt.",
    }


# ---------------------------------------------------------------------------
# Supplemental evidence helpers
# ---------------------------------------------------------------------------

def package_requested_evidence(*, run_id: str, config_path: str | Path | None = None) -> dict[str, Any]:
    """Delegate to the evidence layer to append feedback-requested evidence for a candidate run."""
    from campaign.evidence import review

    return review.package_requested_evidence(candidate_run_id=run_id, config_path=config_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qualitative candidate lifecycle workflow gate.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true", help="Summarize campaign workflow state.")
    action.add_argument("--baseline-guide", action="store_true", help="Print the baseline bootstrap command guide.")
    action.add_argument("--prepare-candidate", action="store_true", help="Create pending_proposal.md.")
    action.add_argument("--preflight-train", action="store_true", help="Validate readiness to run train.py.")
    action.add_argument("--post-train", metavar="RUN_ID", help="Attach proposal and report the next review command.")
    action.add_argument("--preflight-review", metavar="RUN_ID", help="Validate readiness to build review evidence.")
    action.add_argument("--mark-awaiting-feedback", metavar="RUN_ID", help="Mark a reviewed run awaiting feedback.")
    action.add_argument("--resolve-run", metavar="RUN_ID", help="Resolve an invalid or incomplete run.")
    action.add_argument("--package-requested-evidence", metavar="RUN_ID", help="Package requested supplemental evidence.")
    parser.add_argument("--proposal-file", default=None, help="Proposal markdown file for --prepare-candidate.")
    parser.add_argument("--force", action="store_true", help="Overwrite pending proposal when preparing a candidate.")
    parser.add_argument("--recovery-action", choices=("retry", "abandon"), default=None)
    parser.add_argument("--reason-file", default=None)
    return parser.parse_args()


def main() -> dict[str, Any]:
    """CLI entry point: dispatch the requested workflow-gate action (status, prepare, preflight, post-train, review, recovery)."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    if args.status:
        result = campaign_status(args.config)
    elif args.baseline_guide:
        result = baseline_training_guide()
    elif args.prepare_candidate:
        if args.proposal_file is None:
            raise RuntimeError("--prepare-candidate requires --proposal-file.")
        result = prepare_candidate(proposal_file=args.proposal_file, config_path=args.config, force=bool(args.force))
    elif args.preflight_train:
        result = preflight_train(config_path=args.config)
    elif args.post_train is not None:
        result = post_train(run_id=str(args.post_train), config_path=args.config)
    elif args.preflight_review is not None:
        result = preflight_review(run_id=str(args.preflight_review), config_path=args.config)
    elif args.mark_awaiting_feedback is not None:
        result = mark_awaiting_feedback(run_id=str(args.mark_awaiting_feedback), config_path=args.config)
    elif args.package_requested_evidence is not None:
        result = package_requested_evidence(run_id=str(args.package_requested_evidence), config_path=args.config)
    else:
        if args.recovery_action is None or args.reason_file is None:
            raise RuntimeError("--resolve-run requires --recovery-action and --reason-file.")
        result = resolve_run(
            run_id=str(args.resolve_run),
            action=str(args.recovery_action),
            reason_file=args.reason_file,
            config_path=args.config,
        )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
