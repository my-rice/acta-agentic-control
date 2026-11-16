from __future__ import annotations

from campaign.utils import records as _records

import argparse
import copy
import json
from pathlib import Path
from typing import Any
from campaign.utils.paths import goal_snapshots_dir

from campaign.utils import (
    atomic_write_json,
    atomic_write_text,
    append_journal_entry,
    assert_configured_paths_are_not_test_outputs,
    build_incumbent_pointer,
    campaign_path,
    configured_archive_folds,
    dump_minimal_yaml,
    journal_path,
    load_goals,
    load_qualitative_config,
    parse_run_id,
    read_current_incumbent_pointer,
    read_json_object,
    read_run_state,
    require_explicit_config_path,
    resolve_cli_config_path,
    local_timestamp,
    validate_goal_document,
    write_incumbent_pointer,
    write_json_guarded,
)



REQUIRED_PATCH_KEYS = frozenset(
    {
        "feedback_id",
        "candidate_run",
        "source_goal_version",
        "change_class",
        "requires_new_goal_version",
        "summary",
        "current_search_focus",
    }
)
OPTIONAL_LIST_KEYS = frozenset(
    {
        "preference_additions",
        "preference_updates",
        "tradeoff_additions",
        "hard_constraint_additions",
        "open_questions",
        "diagnostic_requests",
    }
)
MATERIAL_CHANGE_CLASSES = frozenset(
    {
        "new_preference",
        "priority_change",
        "tradeoff_change",
        "hard_constraint",
        "guardrail_threshold",
    }
)
ALLOWED_CHANGE_CLASSES = MATERIAL_CHANGE_CLASSES | frozenset({"wording", "task_change"})


# ---------------------------------------------------------------------------
# Goal snapshot helpers
# ---------------------------------------------------------------------------

def _snapshot_path(snapshot_dir: Path, goal_version: int, feedback_id: str, phase: str) -> Path:
    safe_feedback_id = str(feedback_id).replace("/", "_")
    return snapshot_dir / f"goal_v{int(goal_version):03d}_{phase}_{safe_feedback_id}.yaml"


# ---------------------------------------------------------------------------
# Patch validation and context helpers
# ---------------------------------------------------------------------------

def _validate_patch_shape(patch: dict[str, Any]) -> None:
    """Check a goal patch has the required keys and a valid change_class, goal-version flag, summary, search focus, and optional list fields."""
    missing = sorted(REQUIRED_PATCH_KEYS - set(patch))
    if missing:
        raise ValueError(f"Goal patch is missing required keys: {missing}")
    change_class = str(patch["change_class"])
    if change_class not in ALLOWED_CHANGE_CLASSES:
        raise ValueError(f"Invalid change_class {change_class!r}.")
    if change_class == "task_change":
        raise RuntimeError("Goal patch requires a new campaign; task_change cannot be applied in this campaign.")
    if not isinstance(patch["requires_new_goal_version"], bool):
        raise ValueError("requires_new_goal_version must be a boolean.")
    if change_class in MATERIAL_CHANGE_CLASSES and not patch["requires_new_goal_version"]:
        raise ValueError(f"{change_class} requires a new goal version.")
    if not str(patch["summary"]).strip():
        raise ValueError("summary must be a non-empty string.")
    if not isinstance(patch["current_search_focus"], (dict, str)):
        raise ValueError("current_search_focus must be a mapping or string.")
    for key in OPTIONAL_LIST_KEYS:
        if key in patch and not isinstance(patch[key], list):
            raise ValueError(f"{key} must be a list when present.")


def _load_context(
    *,
    candidate_run_id: str,
    config_path: str | Path | None,
) -> dict[str, Any]:
    parse_run_id(candidate_run_id)
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    assert_configured_paths_are_not_test_outputs(qualitative_config)
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    goals_path = campaign_path(qualitative_config, "goals_path")
    run_dir = runs_dir / candidate_run_id
    feedback_path = _records.feedback_record(run_dir)
    decision_path = _records.decision_record(run_dir)
    if not feedback_path.exists():
        raise RuntimeError(f"Missing validated feedback: {feedback_path}")
    if not decision_path.exists():
        raise RuntimeError(f"Missing decision artifact: {decision_path}")
    feedback = read_json_object(feedback_path)
    decision = read_json_object(decision_path)
    if str(feedback.get("candidate_run")) != candidate_run_id:
        raise ValueError("feedback candidate_run does not match requested run.")
    if str(decision.get("candidate_run")) != candidate_run_id:
        raise ValueError("decision candidate_run does not match requested run.")
    if decision.get("goal_changed") is not True:
        raise RuntimeError("Goal-update resolution requires a decision record with goal_changed == true.")
    goals = load_goals(goals_path)
    return {
        "qualitative_config": qualitative_config,
        "run_dir": run_dir,
        "feedback_path": feedback_path,
        "decision_path": decision_path,
        "goals_path": goals_path,
        "feedback": feedback,
        "decision": decision,
        "goals": goals,
    }


def _validate_patch_identity(
    patch: dict[str, Any],
    *,
    candidate_run_id: str,
    feedback: dict[str, Any],
    decision: dict[str, Any],
    goals: dict[str, Any],
) -> None:
    """Shape-check the patch, then cross-check its feedback_id, candidate_run, and source_goal_version against feedback.json, the decision record, and goals.yaml."""
    _validate_patch_shape(patch)
    if str(patch["feedback_id"]) != str(feedback.get("feedback_id")):
        raise ValueError("Goal patch feedback_id does not match feedback.json.")
    if str(patch["feedback_id"]) != str(decision.get("feedback_id")):
        raise ValueError("Goal patch feedback_id does not match the decision record.")
    if str(patch["candidate_run"]) != candidate_run_id:
        raise ValueError("Goal patch candidate_run does not match requested run.")
    source_goal_version = int(patch["source_goal_version"])
    if source_goal_version != int(feedback.get("goal_version", -1)):
        raise ValueError("Goal patch source_goal_version does not match feedback.json.")
    if source_goal_version != int(decision.get("goal_version", -1)):
        raise ValueError("Goal patch source_goal_version does not match the decision record.")
    if source_goal_version != int(goals["goal_version"]):
        raise RuntimeError("goals.yaml is not at the patch source_goal_version.")
    if bool(patch["requires_new_goal_version"]):
        if "initial_incumbent_run" not in patch:
            raise ValueError("Material goal patches require initial_incumbent_run.")
        allowed = {
            str(decision.get("previous_incumbent_run", "")),
            str(decision.get("post_decision_incumbent_run", "")),
        }
        if str(patch["initial_incumbent_run"]) not in allowed:
            raise ValueError("initial_incumbent_run must select the reviewed incumbent or accepted candidate.")


# ---------------------------------------------------------------------------
# Goal patch application helpers
# ---------------------------------------------------------------------------

def _target_goal_version(patch: dict[str, Any]) -> int:
    source = int(patch["source_goal_version"])
    if bool(patch["requires_new_goal_version"]):
        return source + 1
    return source


def _with_introduced_by(item: dict[str, Any], feedback_id: str) -> dict[str, Any]:
    next_item = dict(item)
    next_item.setdefault("introduced_by", feedback_id)
    return next_item


def _without_operationalization(item: dict[str, Any]) -> dict[str, Any]:
    next_item = dict(item)
    next_item.pop("operationalization", None)
    return next_item


def _merge_preference_update(preferences: list[Any], update: dict[str, Any]) -> None:
    update = _without_operationalization(update)
    preference_id = str(update.get("id", ""))
    if not preference_id:
        raise ValueError("preference_updates entries must include id.")
    for preference in preferences:
        if isinstance(preference, dict) and str(preference.get("id")) == preference_id:
            for key, value in update.items():
                if key != "id":
                    preference[key] = value
            return
    raise ValueError(f"Cannot update unknown preference id {preference_id!r}.")


def _normalized_search_focus(value: dict[str, Any] | str, feedback_id: str) -> dict[str, Any]:
    if isinstance(value, str):
        return {"description": value, "based_on": [feedback_id]}
    focus = dict(value)
    based_on = list(focus.get("based_on", []))
    if feedback_id not in based_on:
        based_on.append(feedback_id)
    focus["based_on"] = based_on
    return focus


def _apply_patch_to_goals(goals: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    feedback_id = str(patch["feedback_id"])
    next_goals = copy.deepcopy(goals)
    next_goals["goal_version"] = _target_goal_version(patch)
    next_goals["current_search_focus"] = _normalized_search_focus(patch["current_search_focus"], feedback_id)
    next_goals.setdefault("tradeoffs", [])
    next_goals.setdefault("hard_behavioral_constraints", [])
    next_goals.setdefault("open_questions", [])

    preferences = next_goals.setdefault("preferences", [])
    for addition in patch.get("preference_additions", []):
        if not isinstance(addition, dict):
            raise ValueError("preference_additions entries must be mappings.")
        item = _with_introduced_by(_without_operationalization(addition), feedback_id)
        item.setdefault("status", "active")
        preferences.append(item)
    for update in patch.get("preference_updates", []):
        if not isinstance(update, dict):
            raise ValueError("preference_updates entries must be mappings.")
        _merge_preference_update(preferences, update)
    for addition in patch.get("tradeoff_additions", []):
        if not isinstance(addition, dict):
            raise ValueError("tradeoff_additions entries must be mappings.")
        next_goals["tradeoffs"].append(_with_introduced_by(addition, feedback_id))
    for addition in patch.get("hard_constraint_additions", []):
        if not isinstance(addition, dict):
            raise ValueError("hard_constraint_additions entries must be mappings.")
        next_goals["hard_behavioral_constraints"].append(_with_introduced_by(addition, feedback_id))
    for question in patch.get("open_questions", []):
        if not isinstance(question, dict):
            raise ValueError("open_questions entries must be mappings.")
        next_goals["open_questions"].append(question)
    diagnostics = patch.get("diagnostic_requests", [])
    if diagnostics:
        next_goals.setdefault("diagnostic_requests", [])
        for diagnostic in diagnostics:
            if not isinstance(diagnostic, dict):
                raise ValueError("diagnostic_requests entries must be mappings.")
            next_goals["diagnostic_requests"].append(_with_introduced_by(diagnostic, feedback_id))
    return next_goals


def _pointer_for_run(qualitative_config: dict[str, Any], run_id: str, goal_version: int) -> dict[str, Any]:
    run_dir = campaign_path(qualitative_config, "runs_dir") / run_id
    state = read_run_state(run_dir / "run.json")
    return build_incumbent_pointer(
        run_dir=run_dir,
        run_id=run_id,
        goal_version=goal_version,
        expected_folds=configured_archive_folds(qualitative_config),
        run_state=state,
        require_checkpoints=True,
    )


def _journal_text(result: dict[str, Any], *, base_dir: Path) -> str:
    return "\n".join(
        [
            f"## {result['candidate_run']} - goal update",
            "",
            "### Goal / Incumbent",
            f"Goal version {result['source_goal_version']} -> {result['new_goal_version']}. "
            f"Incumbent reference: {result['incumbent_run']}.",
            "",
            "### Feedback And Decision",
            f"Feedback: {result['feedback_id']}. Change class: {result['change_class']}.",
            f"Summary: {result['summary']}",
            "",
            "### Run And Evidence",
            "Artifacts: "
            f"patch={journal_path(result['patch_path'], base_dir=base_dir)}, "
            f"before={journal_path(result['before_snapshot_path'], base_dir=base_dir)}, "
            f"after={journal_path(result['after_snapshot_path'], base_dir=base_dir)}.",
            "",
            "### Next Safe Step",
            "Continue only after workflow status reports no unresolved goal-change blocker.",
        ]
    )


# ---------------------------------------------------------------------------
# Goal update commands
# ---------------------------------------------------------------------------

def plan_goal_update(
    *,
    candidate_run_id: str,
    patch_file: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a goal patch against feedback/decision context and compute the updated goals, without writing anything."""
    context = _load_context(candidate_run_id=candidate_run_id, config_path=config_path)
    patch_path = Path(patch_file)
    patch = read_json_object(patch_path)
    _validate_patch_identity(
        patch,
        candidate_run_id=candidate_run_id,
        feedback=context["feedback"],
        decision=context["decision"],
        goals=context["goals"],
    )
    updated_goals = _apply_patch_to_goals(context["goals"], patch)
    validate_goal_document(updated_goals)
    before_snapshot = _snapshot_path(
        goal_snapshots_dir(context["qualitative_config"]),
        int(context["goals"]["goal_version"]),
        str(patch["feedback_id"]),
        "before",
    )
    after_snapshot = _snapshot_path(
        goal_snapshots_dir(context["qualitative_config"]),
        int(updated_goals["goal_version"]),
        str(patch["feedback_id"]),
        "after",
    )
    return {
        **context,
        "patch": patch,
        "patch_path": patch_path,
        "updated_goals": updated_goals,
        "proposal_path": context["run_dir"] / "goal_update_proposal.json",
        "goal_update_path": context["run_dir"] / "goal_update.json",
        "before_snapshot_path": before_snapshot,
        "after_snapshot_path": after_snapshot,
        "new_goal_version": int(updated_goals["goal_version"]),
    }


def propose_goal_update(
    *,
    candidate_run_id: str,
    patch_file: str | Path,
    config_path: str | Path | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write a goal-update proposal for a validated patch, recording the intended version bump without applying it."""
    plan = plan_goal_update(candidate_run_id=candidate_run_id, patch_file=patch_file, config_path=config_path)
    proposal = {
        "status": "proposed",
        "created_at": local_timestamp(),
        "candidate_run": candidate_run_id,
        "feedback_id": str(plan["patch"]["feedback_id"]),
        "source_goal_version": int(plan["patch"]["source_goal_version"]),
        "new_goal_version": int(plan["new_goal_version"]),
        "change_class": str(plan["patch"]["change_class"]),
        "summary": str(plan["patch"]["summary"]),
        "patch_path": str(plan["patch_path"]),
    }
    if dry_run:
        return {"status": "planned", "proposal": proposal}
    write_json_guarded(
        plan["proposal_path"],
        proposal,
        force=force,
        message=f"Refusing to overwrite existing goal update artifact: {plan['proposal_path']}",
    )
    return {"status": "proposed", "proposal": proposal, "proposal_path": str(plan["proposal_path"])}


def apply_goal_update(
    *,
    candidate_run_id: str,
    patch_file: str | Path,
    config_path: str | Path | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Apply a validated goal patch: write the versioned goals, snapshots, and goal_update record that clears the goal-change blocker."""
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    existing_path = campaign_path(qualitative_config, "runs_dir") / candidate_run_id / "goal_update.json"
    if existing_path.exists():
        existing = read_json_object(existing_path)
        supplied = read_json_object(Path(patch_file))
        comparable = {
            "candidate_run": candidate_run_id,
            "feedback_id": str(supplied.get("feedback_id")),
            "source_goal_version": int(supplied.get("source_goal_version", -1)),
            "change_class": str(supplied.get("change_class")),
            "summary": str(supplied.get("summary")),
        }
        if all(existing.get(key) == value for key, value in comparable.items()):
            return {"status": "already_applied", "goal_update": existing, "goal_update_path": str(existing_path)}
        raise RuntimeError(f"Goal update event already exists with different content: {existing_path}")
    plan = plan_goal_update(candidate_run_id=candidate_run_id, patch_file=patch_file, config_path=config_path)

    incumbent = read_current_incumbent_pointer(plan["qualitative_config"])
    selected_incumbent_run = str(plan["patch"].get("initial_incumbent_run", incumbent["run_id"]))
    result = {
        "status": "applied",
        "created_at": local_timestamp(),
        "candidate_run": candidate_run_id,
        "feedback_id": str(plan["patch"]["feedback_id"]),
        "source_goal_version": int(plan["patch"]["source_goal_version"]),
        "new_goal_version": int(plan["new_goal_version"]),
        "change_class": str(plan["patch"]["change_class"]),
        "requires_new_goal_version": bool(plan["patch"]["requires_new_goal_version"]),
        "summary": str(plan["patch"]["summary"]),
        "patch_path": str(plan["patch_path"]),
        "before_snapshot_path": str(plan["before_snapshot_path"]),
        "after_snapshot_path": str(plan["after_snapshot_path"]),
        "incumbent_run": selected_incumbent_run,
    }
    if dry_run:
        return {"status": "planned", "goal_update": result}

    goals_text_before = dump_minimal_yaml(plan["goals"])
    goals_text_after = dump_minimal_yaml(plan["updated_goals"])
    if plan["before_snapshot_path"].exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing goal snapshot: {plan['before_snapshot_path']}")
    if plan["after_snapshot_path"].exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing goal snapshot: {plan['after_snapshot_path']}")
    atomic_write_text(plan["before_snapshot_path"], goals_text_before)
    atomic_write_text(plan["after_snapshot_path"], goals_text_after)
    atomic_write_text(plan["goals_path"], goals_text_after)
    load_goals(plan["goals_path"])

    if int(plan["new_goal_version"]) != int(plan["patch"]["source_goal_version"]):
        pointer = _pointer_for_run(
            plan["qualitative_config"], selected_incumbent_run, int(plan["new_goal_version"])
        )
        write_incumbent_pointer(
            pointer,
            campaign_path(plan["qualitative_config"], "incumbents_dir"),
            expected_folds=configured_archive_folds(plan["qualitative_config"]),
        )

    write_json_guarded(
        plan["goal_update_path"],
        result,
        message=f"Refusing to overwrite existing goal update artifact: {plan['goal_update_path']}",
    )
    decision = dict(plan["decision"])
    decision["goal_update_status"] = "applied"
    decision["new_goal_version"] = int(plan["new_goal_version"])
    decision["goal_update_path"] = str(plan["goal_update_path"])
    atomic_write_json(plan["decision_path"], decision)
    search_journal_path = campaign_path(plan["qualitative_config"], "search_journal_path")
    append_journal_entry(
        search_journal_path,
        _journal_text(result, base_dir=search_journal_path.parent),
        event_id=f"goal_update_{result['feedback_id']}",
    )
    return {"status": "applied", "goal_update": result, "goal_update_path": str(plan["goal_update_path"])}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply versioned qualitative goal updates.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    parser.add_argument("--candidate-run", required=True, help="Candidate run ID, e.g. run_001.")
    parser.add_argument("--patch-file", required=True, help="Structured goal patch JSON file.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--propose", action="store_true", help="Validate and archive a goal update proposal.")
    action.add_argument("--apply", action="store_true", help="Apply a validated goal update patch.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned effects without writing.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing goal update artifacts.")
    return parser.parse_args()


def main() -> dict[str, Any]:
    """CLI entry point: propose or apply a versioned goal update from a patch file for a candidate run."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    if args.propose:
        result = propose_goal_update(
            candidate_run_id=str(args.candidate_run),
            patch_file=args.patch_file,
            config_path=args.config,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
    else:
        result = apply_goal_update(
            candidate_run_id=str(args.candidate_run),
            patch_file=args.patch_file,
            config_path=args.config,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
