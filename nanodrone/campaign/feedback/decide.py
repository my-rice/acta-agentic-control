from __future__ import annotations

from campaign.utils import records as _records

import argparse
import os
import json
import re
from pathlib import Path
from typing import Any

from campaign.utils import (
    append_journal_entry,
    append_results_row,
    assert_configured_paths_are_not_test_outputs,
    campaign_path,
    configured_archive_folds,
    journal_path,
    load_qualitative_config,
    parse_run_id,
    read_current_incumbent_pointer,
    read_json_object,
    read_run_state,
    require_explicit_config_path,
    resolve_cli_config_path,
    local_timestamp,
    append_run_status,
    build_incumbent_pointer,
    write_incumbent_pointer,
    write_json_guarded,
)
from campaign.feedback.feedback import manifest_evidence_ids


EXPLICIT_DECISIONS = frozenset({"retain_alternative", "needs_more_evidence", "invalid"})


# ---------------------------------------------------------------------------
# Decision validation helpers
# ---------------------------------------------------------------------------

def _validate_identity(
    *,
    candidate_run_id: str,
    manifest: dict[str, Any],
    feedback: dict[str, Any],
    run_state: dict[str, Any],
    incumbent: dict[str, Any],
) -> None:
    if str(manifest.get("candidate_run")) != candidate_run_id:
        raise ValueError("manifest candidate_run does not match requested run.")
    if str(feedback.get("candidate_run")) != candidate_run_id or str(feedback.get("run_id")) != candidate_run_id:
        raise ValueError("feedback candidate_run/run_id does not match requested run.")
    if str(run_state.get("run_id")) != candidate_run_id:
        raise ValueError("run.json run_id does not match requested run.")
    if int(feedback.get("goal_version", -1)) != int(manifest.get("goal_version", -2)):
        raise ValueError("feedback goal_version does not match manifest.")
    if int(run_state.get("goal_version", -1)) != int(manifest.get("goal_version", -2)):
        raise ValueError("run.json goal_version does not match manifest.")
    if str(feedback.get("incumbent_run")) != str(manifest.get("incumbent_run")):
        raise ValueError("feedback incumbent_run does not match manifest.")
    if str(incumbent.get("run_id")) != str(manifest.get("incumbent_run")):
        raise ValueError("current incumbent does not match the reviewed incumbent.")
    if "review_revision" in feedback and str(feedback["review_revision"]) != str(manifest.get("review_revision")):
        raise ValueError("feedback review_revision does not match the current review manifest.")


# ---------------------------------------------------------------------------
# Decision derivation helpers
# ---------------------------------------------------------------------------

def _derive_decision(feedback: dict[str, Any]) -> tuple[str, str]:
    if feedback.get("needs_confirmation") is True or feedback.get("confirmed") is not True:
        return "needs_more_evidence", "feedback_not_confirmed"

    overall = str(feedback.get("overall_judgment"))
    if overall == "candidate_better":
        return "accept", "human_preferred_candidate"
    if overall == "incumbent_better":
        return "reject", "human_preferred_incumbent"
    if overall == "mixed":
        return "mixed", "human_reported_mixed_tradeoffs"
    if overall == "similar":
        return "mixed", "human_reported_similar"
    if overall == "difficult_to_judge":
        return "needs_more_evidence", "human_reported_difficult_to_judge"
    raise ValueError(f"Unsupported overall_judgment {overall!r}.")


def _final_decision(derived: str, explicit_decision: str | None) -> tuple[str, bool]:
    if explicit_decision is None:
        return derived, False
    if explicit_decision not in EXPLICIT_DECISIONS:
        raise ValueError(
            "--decision may only be one of "
            + ", ".join(sorted(EXPLICIT_DECISIONS))
            + "; accept/reject/mixed are derived from feedback."
        )
    return explicit_decision, True


def _validate_guardrails_for_promotion(run_dir: Path, run_state: dict[str, Any]) -> None:
    if str(run_state.get("guardrail_status")) != "pass":
        raise RuntimeError("Cannot promote a run whose run.json guardrail_status is not pass.")
    guardrails_path = run_dir / "guardrails.json"
    if not guardrails_path.exists():
        raise RuntimeError(f"Missing guardrails.json: {guardrails_path}")
    guardrails = read_json_object(guardrails_path)
    if str(guardrails.get("status")) != "pass":
        raise RuntimeError("Cannot promote a run whose guardrails.json status is not pass.")


# ---------------------------------------------------------------------------
# Journal helpers
# ---------------------------------------------------------------------------

def _section_text(markdown: str, heading: str) -> str | None:
    heading_pattern = r"\s+".join(re.escape(part) for part in heading.split())
    pattern = re.compile(
        rf"^\s*#+\s*{heading_pattern}\s*$"
        r"(.*?)"
        r"(?=^\s*#+\s+|\Z)",
        re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(markdown)
    if match is None:
        return None
    text = " ".join(line.strip() for line in match.group(1).strip().splitlines() if line.strip())
    return text or None


def _proposal_summary(run_dir: Path) -> dict[str, str]:
    proposal_path = run_dir / "proposal.md"
    if not proposal_path.exists():
        return {}
    text = proposal_path.read_text(encoding="utf-8")
    summary = {}
    for output_key, heading in (
        ("hypothesis", "Hypothesis"),
        ("candidate_change", "Candidate Change"),
    ):
        section = _section_text(text, heading)
        if section is not None:
            summary[output_key] = section
    return summary


def _journal_text(
    *,
    candidate_run_id: str,
    decision: dict[str, Any],
    feedback: dict[str, Any],
    raw_feedback_path: Path,
    feedback_path: Path,
    manifest_path: Path,
    report_path: Path,
    run_dir: Path,
    base_dir: Path,
) -> str:
    observations = "; ".join(str(item) for item in feedback.get("observations", [])) or "None recorded."
    axis_bits = []
    for axis in feedback.get("axis_judgments", []):
        if isinstance(axis, dict):
            axis_bits.append(
                f"{axis.get('axis', 'unknown')}: {axis.get('preferred_label', 'unknown')}"
                f" ({axis.get('strength', 'unknown')})"
            )
    axis_summary = "; ".join(axis_bits) or "None recorded."
    proposal = _proposal_summary(run_dir)
    hypothesis = proposal.get("hypothesis", "See archived proposal.")
    candidate_change = proposal.get("candidate_change", "See archived proposal.")
    evidence_ids = ", ".join(str(item) for item in decision.get("selected_evidence_ids", [])) or "None recorded."
    if decision["goal_changed"]:
        next_step = f"Resolve the goal update for {candidate_run_id} before preparing another candidate."
    elif decision["controller_decision"] == "needs_more_evidence":
        next_step = f"Package requested evidence for {candidate_run_id} and collect another feedback event."
    elif decision["promotes_candidate"]:
        next_step = f"{candidate_run_id} is the incumbent parent for the next candidate unless the campaign is stopped."
    else:
        next_step = f"Keep {decision['post_decision_incumbent_run']} as incumbent and prepare a new candidate from that parent."
    return "\n".join(
        [
            f"## {candidate_run_id} - decision",
            "",
            f"- **Changed:** {candidate_change}",
            f"- **Hypothesis:** {hypothesis}",
            f"- **Result:** Goal v{decision['goal_version']}; previous incumbent={decision['previous_incumbent_run']}; "
            f"post-decision incumbent={decision['post_decision_incumbent_run']}. Evidence: ids={evidence_ids}; "
            f"report={journal_path(report_path, base_dir=base_dir)}, manifest={journal_path(manifest_path, base_dir=base_dir)}.",
            f"- **Feedback:** {decision['feedback_id']}; observations={observations}; axes={axis_summary}; "
            f"structured={journal_path(feedback_path, base_dir=base_dir)}, raw={journal_path(raw_feedback_path, base_dir=base_dir)}.",
            f"- **Decision:** {decision['controller_decision']}; goal_changed={decision['goal_changed']}; "
            f"agent_interpretations={json.dumps(feedback.get('agent_interpretations', []), allow_nan=False)}; "
            f"goal_updates={json.dumps(feedback.get('goal_updates', []), allow_nan=False)}.",
            f"- **Next:** {next_step}",
        ]
    )


# ---------------------------------------------------------------------------
# Decision commands
# ---------------------------------------------------------------------------

def plan_decision(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
    explicit_decision: str | None = None,
) -> dict[str, Any]:
    """Derive the campaign decision from validated feedback and check the promotion gate, without mutating any state."""
    parse_run_id(candidate_run_id)
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    assert_configured_paths_are_not_test_outputs(qualitative_config)

    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / candidate_run_id
    run_json_path = run_dir / "run.json"
    manifest_path = _records.review_directory(run_dir) / "manifest.json"
    feedback_path = _records.feedback_record(run_dir)
    raw_feedback_path = _records.raw_feedback_record(run_dir)
    report_path = _records.review_directory(run_dir) / "report.md"

    if not run_json_path.exists():
        raise RuntimeError(f"Missing run state: {run_json_path}")
    if not manifest_path.exists():
        raise RuntimeError(f"Missing review manifest: {manifest_path}")
    if not feedback_path.exists():
        raise RuntimeError(f"Missing validated feedback: {feedback_path}")
    decision_path = run_dir / "decision_events" / (str(read_json_object(feedback_path)["feedback_id"]) + ".json")

    if not raw_feedback_path.is_file():
        raise RuntimeError("Missing original raw feedback.")
    run_state = read_run_state(run_json_path)
    manifest = read_json_object(manifest_path)
    feedback = read_json_object(feedback_path)
    incumbent = read_current_incumbent_pointer(qualitative_config)
    incumbent_state = read_run_state(runs_dir / str(incumbent["run_id"]) / "run.json")
    _validate_identity(
        candidate_run_id=candidate_run_id,
        manifest=manifest,
        feedback=feedback,
        run_state=run_state,
        incumbent=incumbent,
    )
    if str(run_state.get("status")) != "feedback_recorded":
        raise RuntimeError("Run must have feedback_recorded status before a decision can be applied.")

    derived_decision, reason = _derive_decision(feedback)
    controller_decision, explicit_override = _final_decision(derived_decision, explicit_decision)
    promotes_candidate = controller_decision == "accept"
    if promotes_candidate:
        if derived_decision != "accept":
            raise RuntimeError("Cannot explicitly promote a candidate unless feedback derives accept.")
        _validate_guardrails_for_promotion(run_dir, run_state)
        build_incumbent_pointer(
            run_dir=run_dir,
            run_id=candidate_run_id,
            goal_version=int(manifest["goal_version"]),
            expected_folds=configured_archive_folds(qualitative_config),
            run_state=run_state,
            require_checkpoints=True,
        )

    post_incumbent = candidate_run_id if promotes_candidate else str(incumbent["run_id"])
    now = local_timestamp()
    feedback_id = str(feedback["feedback_id"])
    decision = {
        "decision_id": f"decision_{feedback_id}",
        "created_at": now,
        "candidate_run": candidate_run_id,
        "previous_incumbent_run": str(incumbent["run_id"]),
        "post_decision_incumbent_run": post_incumbent,
        "goal_version": int(manifest["goal_version"]),
        "feedback_id": feedback_id,
        "derived_decision": derived_decision,
        "controller_decision": controller_decision,
        "human_decision": controller_decision,
        "decision_reason": reason,
        "explicit_override": explicit_override,
        "promotes_candidate": promotes_candidate,
        "goal_changed": bool(feedback.get("goal_updates", [])),
        "selected_evidence_ids": manifest_evidence_ids(manifest),
        "paths": {
            "raw_feedback": os.path.relpath(raw_feedback_path, decision_path.parent),
            "structured_feedback": os.path.relpath(feedback_path, decision_path.parent),
            "manifest": os.path.relpath(manifest_path, decision_path.parent),
            "report": os.path.relpath(report_path, decision_path.parent),
        },
    }
    return {
        "decision": decision,
        "qualitative_config": qualitative_config,
        "run_dir": run_dir,
        "run_state": run_state,
        "run_json_path": run_json_path,
        "decision_path": decision_path,
        "feedback": feedback,
        "manifest_path": manifest_path,
        "feedback_path": feedback_path,
        "raw_feedback_path": raw_feedback_path,
        "report_path": report_path,
    }


def apply_decision(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
    explicit_decision: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply a planned decision: record it, promote the candidate to incumbent on accept, and update the ledger/journal."""
    parse_run_id(candidate_run_id)
    config = load_qualitative_config(require_explicit_config_path(config_path))
    assert_configured_paths_are_not_test_outputs(config)
    recovery_plan = None
    retry_run = campaign_path(config, "runs_dir") / candidate_run_id
    current_feedback = _records.feedback_record(retry_run)
    if current_feedback.exists():
        feedback_id = str(read_json_object(current_feedback)["feedback_id"])
        existing_path = retry_run / "decision_events" / (feedback_id + ".json")
        if existing_path.exists():
            existing = read_json_object(existing_path)
            manifest = read_json_object(_records.review_directory(retry_run) / "manifest.json")
            feedback = read_json_object(current_feedback)
            if feedback.get("review_revision", manifest["review_revision"]) != manifest["review_revision"]:
                raise ValueError("Feedback review_revision does not match the current review.")
            derived, _ = _derive_decision(feedback)
            final, _ = _final_decision(derived, explicit_decision)
            if existing.get("controller_decision") != final or existing.get("feedback_id") != feedback_id:
                raise RuntimeError("Decision retry conflicts with the applied outcome.")
            state = read_run_state(retry_run / "run.json")
            if state.get("status") != "feedback_recorded":
                return {"status": "already_applied", "decision": existing, "decision_path": str(existing_path)}
            raw_path = _records.raw_feedback_record(retry_run)
            if not raw_path.is_file():
                raise RuntimeError("Missing original raw feedback for decision recovery.")
            recovery_plan = {"decision": existing, "qualitative_config": config, "run_dir": retry_run,
                             "run_state": state, "run_json_path": retry_run / "run.json",
                             "decision_path": existing_path, "feedback": feedback,
                             "feedback_path": current_feedback, "raw_feedback_path": raw_path,
                             "manifest_path": _records.review_directory(retry_run) / "manifest.json",
                             "report_path": _records.review_directory(retry_run) / "report.md"}
    plan = recovery_plan or plan_decision(
        candidate_run_id=candidate_run_id,
        config_path=config_path,
        explicit_decision=explicit_decision,
    )
    decision = plan["decision"]
    decision_path: Path = plan["decision_path"]
    decision_event_path = plan["run_dir"] / "decision_events" / f"{decision['feedback_id']}.json"
    if dry_run:
        return {"status": "planned", "decision": decision}

    qualitative_config = plan["qualitative_config"]
    run_dir: Path = plan["run_dir"]
    run_state: dict[str, Any] = plan["run_state"]
    feedback: dict[str, Any] = plan["feedback"]
    incumbents_dir = campaign_path(qualitative_config, "incumbents_dir")
    results_path = campaign_path(qualitative_config, "results_path")
    search_journal_path = campaign_path(qualitative_config, "search_journal_path")

    write_json_guarded(
        decision_event_path,
        decision,
        idempotent=True,
        message=f"Refusing to overwrite existing decision artifact: {decision_event_path}",
    )
    is_terminal = decision["controller_decision"] != "needs_more_evidence"
    if decision["promotes_candidate"]:
        pointer = build_incumbent_pointer(
            run_dir=run_dir,
            run_id=candidate_run_id,
            goal_version=int(decision["goal_version"]),
            expected_folds=configured_archive_folds(qualitative_config),
            run_state=run_state,
            require_checkpoints=True,
        )
        write_incumbent_pointer(
            pointer,
            incumbents_dir,
            expected_folds=configured_archive_folds(qualitative_config),
        )

    if is_terminal:
        append_results_row(
            results_path,
            {
            "iteration": int(parse_run_id(candidate_run_id)),
            "commit": str(run_state.get("commit", "unknown")),
            "goal_version": int(decision["goal_version"]),
            "incumbent_run": decision["post_decision_incumbent_run"],
            "guardrail_status": str(run_state.get("guardrail_status", "unknown")),
            "human_decision": decision["controller_decision"],
            "feedback_id": decision["feedback_id"],
            "val_benchmark_score": run_state.get("validation_benchmark_score_mean", "NA"),
            "val_mean_cost": run_state.get("validation_mean_cost_mean", "NA"),
            "description": str(run_state.get("candidate_description", f"decision for {candidate_run_id}")),
            },
        )
    append_journal_entry(
        search_journal_path,
        _journal_text(
            candidate_run_id=candidate_run_id,
            decision=decision,
            feedback=feedback,
            raw_feedback_path=plan["raw_feedback_path"],
            feedback_path=plan["feedback_path"],
            manifest_path=plan["manifest_path"],
            report_path=plan["report_path"],
            run_dir=run_dir,
            base_dir=search_journal_path.parent,
        ),
        event_id=str(decision["decision_id"]),
    )
    run_state["current_decision_feedback_id"] = str(decision["feedback_id"])
    append_run_status(
        plan["run_json_path"],
        run_state,
        "decided" if is_terminal else "awaiting_more_evidence",
        {
            "decision_path": str(decision_path.relative_to(run_dir)),
            "human_decision": decision["controller_decision"],
            "controller_decision": decision["controller_decision"],
            "feedback_id": decision["feedback_id"],
            "incumbent_run": decision["post_decision_incumbent_run"],
        },
    )
    return {"status": "applied", "decision": decision, "decision_path": str(decision_path)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply validated qualitative feedback decisions.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    parser.add_argument("--candidate-run", required=True, help="Candidate run ID, e.g. run_001.")
    parser.add_argument("--decision", default=None, help="Optional explicit non-ordinary decision.")
    parser.add_argument("--apply", action="store_true", help="Apply the decision side effects.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned decision without writing.")
    return parser.parse_args()


def main() -> dict[str, Any]:
    """CLI entry point: plan or apply the decision for a candidate run from its validated feedback."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    if args.apply == args.dry_run:
        raise RuntimeError("Specify exactly one of --apply or --dry-run.")
    result = apply_decision(
        candidate_run_id=str(args.candidate_run),
        config_path=args.config,
        explicit_decision=args.decision,
        dry_run=bool(args.dry_run),
    )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
