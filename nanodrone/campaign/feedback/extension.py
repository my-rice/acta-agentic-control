from __future__ import annotations

from campaign.utils import records as _records

import argparse
import json
from pathlib import Path
from typing import Any

from campaign.utils import (
    append_preference_extension_event,
    append_journal_entry,
    assert_configured_paths_are_not_test_outputs,
    load_campaign_context,
    local_timestamp,
    parse_run_id,
    read_json_object,
    resolve_cli_config_path,
    write_json_guarded,
)




# ---------------------------------------------------------------------------
# Extension validation helpers
# ---------------------------------------------------------------------------

def _load_campaign_artifacts(*, candidate_run_id: str, config_path: str | Path | None) -> dict[str, Any]:
    parse_run_id(candidate_run_id)
    campaign = load_campaign_context(
        config_path,
        path_keys=("runs_dir", "search_journal_path", "preference_extensions_path"),
    )
    qualitative_config = campaign["qualitative_config"]
    assert_configured_paths_are_not_test_outputs(qualitative_config)
    run_dir = campaign["runs_dir"] / candidate_run_id
    manifest_path = _records.review_directory(run_dir) / "manifest.json"
    feedback_path = _records.feedback_record(run_dir)
    decision_path = _records.decision_record(run_dir)
    for path, description in (
        (manifest_path, "review manifest"),
        (feedback_path, "feedback.json"),
        (decision_path, "decision record"),
    ):
        if not path.exists():
            raise RuntimeError(f"Missing {description}: {path}")
    return {
        "run_dir": run_dir,
        "feedback": read_json_object(feedback_path),
        "decision": read_json_object(decision_path),
        "journal_path": campaign["search_journal_path"],
        "extensions_path": campaign["preference_extensions_path"],
    }


def _validate_extension(*, candidate_run_id: str, payload: dict[str, Any], feedback: dict[str, Any], decision: dict[str, Any]) -> None:
    if not str(payload.get("extension_id", "")).strip():
        raise ValueError("extension_id must be non-empty.")
    if not isinstance(payload.get("summary"), str) or not payload["summary"].strip():
        raise ValueError("summary must be a non-empty string.")
    if str(feedback.get("candidate_run")) != candidate_run_id or str(feedback.get("run_id")) != candidate_run_id:
        raise ValueError("feedback candidate_run/run_id does not match requested run.")
    if str(decision.get("candidate_run")) != candidate_run_id:
        raise ValueError("decision candidate_run does not match requested run.")
    if str(payload.get("feedback_id")) != str(feedback.get("feedback_id")):
        raise ValueError("extension feedback_id does not match feedback.json.")
    if feedback.get("confirmed") is not True or feedback.get("needs_confirmation") is True:
        raise RuntimeError("Preference-derived extensions require confirmed feedback.")


# ---------------------------------------------------------------------------
# Extension commands
# ---------------------------------------------------------------------------

def register_extension(
    *,
    candidate_run_id: str,
    extension_file: str | Path,
    config_path: str | Path | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Register a feedback-motivated recurring diagnostic or proxy permission, authorizing (but not implementing) future use."""
    campaign = _load_campaign_artifacts(candidate_run_id=candidate_run_id, config_path=config_path)
    payload = read_json_object(Path(extension_file))
    _validate_extension(
        candidate_run_id=candidate_run_id,
        payload=payload,
        feedback=campaign["feedback"],
        decision=campaign["decision"],
    )
    target_path = campaign["run_dir"] / "preference_extension.json"
    registry_event = {
        **payload,
        "candidate_run": candidate_run_id,
        "run_local_artifact": str(target_path),
    }
    plan = {
        "status": "planned",
        "candidate_run": candidate_run_id,
        "extension": payload,
        "target_path": str(target_path),
        "extensions_path": str(campaign["extensions_path"]),
        "journal_path": str(campaign["journal_path"]),
    }
    if dry_run:
        return plan
    write_json_guarded(
        target_path,
        payload,
        force=force,
        message=f"Refusing to overwrite existing preference extension artifact: {target_path}",
    )
    append_preference_extension_event(campaign["extensions_path"], registry_event)
    append_journal_entry(
        campaign["journal_path"],
        "\n".join(
            [
                f"## Preference extension {payload['extension_id']}",
                "",
                f"- candidate_run: {candidate_run_id}",
                f"- feedback_id: {payload.get('feedback_id')}",
                f"- extension_type: {payload.get('extension_type')}",
                f"- status: {payload.get('status')}",
                f"- registered_at: {local_timestamp()}",
                f"- artifact: {target_path}",
            ]
        ),
        event_id=f"preference_extension_{payload['extension_id']}",
    )
    return {**plan, "status": "registered"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record a human-approved feedback-derived diagnostic or proxy permission.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    parser.add_argument("--candidate-run", required=True, help="Candidate run ID, e.g. run_001.")
    parser.add_argument("--extension-file", required=True, help="Structured preference extension JSON file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print planned writes without modifying files.")
    parser.add_argument("--force", action="store_true", help="Overwrite the run-local extension artifact.")
    return parser.parse_args()


def main() -> dict[str, Any]:
    """CLI entry point: register a preference-derived diagnostic/proxy extension for a candidate run."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    result = register_extension(
        candidate_run_id=str(args.candidate_run),
        extension_file=args.extension_file,
        config_path=args.config,
        dry_run=bool(args.dry_run),
        force=bool(args.force),
    )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
