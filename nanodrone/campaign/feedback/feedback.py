from __future__ import annotations

from campaign.utils import records as _records

import argparse
import json
from pathlib import Path
from typing import Any

from campaign.utils import (
    atomic_write_json,
    append_journal_entry,
    append_run_status,
    campaign_path,
    journal_path,
    load_qualitative_config,
    next_feedback_id,
    parse_run_id,
    read_json_object,
    read_run_state,
    require_explicit_config_path,
    require_list,
    resolve_cli_config_path,
    write_json_guarded,
)



REQUIRED_FEEDBACK_KEYS = frozenset(
    {
        "feedback_id",
        "run_id",
        "goal_version",
        "incumbent_run",
        "candidate_run",
        "overall_judgment",
        "axis_judgments",
        "observations",
        "goal_updates",
        "requested_evidence",
        "human_confidence",
        "agent_interpretations",
        "needs_confirmation",
        "confirmed",
    }
)
ALLOWED_OVERALL_JUDGMENTS = frozenset(
    {"candidate_better", "incumbent_better", "mixed", "similar", "difficult_to_judge"}
)
ALLOWED_STRENGTHS = frozenset({"weak", "medium", "strong"})
ALLOWED_CONFIDENCE = frozenset({"low", "medium", "high"})
ALLOWED_PREFERRED_LABELS = frozenset({"candidate", "incumbent", "none", "mixed"})


# ---------------------------------------------------------------------------
# Feedback file and run-state helpers
# ---------------------------------------------------------------------------

def _reject_managed_feedback_inputs(
    *,
    raw_feedback_file: str | Path,
    structured_feedback_file: str | Path,
    managed_outputs: dict[str, Path],
) -> None:
    supplied_inputs = {
        "--raw-feedback-file": Path(raw_feedback_file),
        "--structured-feedback-file": Path(structured_feedback_file),
    }
    collisions: list[str] = []
    for input_name, input_path in supplied_inputs.items():
        input_resolved = input_path.expanduser().resolve()
        for output_name, output_path in managed_outputs.items():
            if input_resolved == output_path.expanduser().resolve():
                collisions.append(f"{input_name} points at managed output {output_name}: {output_path}")
    if collisions:
        raise ValueError(
            "Feedback input files must be separate scratch files, not files written by the pipeline. "
            + " ".join(collisions)
        )


def load_manifest(candidate_run_id: str, config_path: str | Path | None = None) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """Load a candidate run's review manifest, returning it with the run directory and qualitative config."""
    parse_run_id(candidate_run_id)
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    candidate_run_dir = runs_dir / candidate_run_id
    manifest_path = _records.review_directory(candidate_run_dir) / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing review manifest: {manifest_path}. Run python -m campaign.evidence.review --candidate-run run_NNN --package-review first.")
    manifest = read_json_object(manifest_path)
    if str(manifest.get("candidate_run")) != candidate_run_id:
        raise ValueError("manifest.json candidate_run does not match requested run.")
    return manifest, candidate_run_dir, qualitative_config


def _require_awaiting_feedback(candidate_run_dir: Path, candidate_run_id: str) -> dict[str, Any]:
    run_json_path = candidate_run_dir / "run.json"
    state = read_run_state(run_json_path)
    if str(state.get("run_id")) != candidate_run_id:
        raise ValueError("run.json run_id does not match requested run.")
    if str(state.get("status")) != "awaiting_feedback":
        raise RuntimeError("Run must be marked awaiting_feedback before feedback can be requested or stored.")
    return state


def _mark_feedback_recorded(
    *,
    candidate_run_dir: Path,
    run_state: dict[str, Any],
    feedback_id: str,
    raw_feedback_path: Path,
    structured_feedback_path: Path,
) -> None:
    feedback_ids = list(run_state.get("feedback_ids", []))
    if feedback_id not in feedback_ids:
        feedback_ids.append(feedback_id)
    append_run_status(
        candidate_run_dir / "run.json",
        run_state,
        "feedback_recorded",
        {
            "feedback_id": feedback_id,
            "raw_feedback_path": str(raw_feedback_path.relative_to(candidate_run_dir)),
            "feedback_path": str(structured_feedback_path.relative_to(candidate_run_dir)),
            "feedback_ids": feedback_ids,
        },
        allow_overwrite=True,
    )


# ---------------------------------------------------------------------------
# Candidate feedback prompt and schema helpers
# ---------------------------------------------------------------------------

def manifest_evidence_ids(manifest: dict[str, Any]) -> list[str]:
    return [str(item["evidence_id"]) for item in manifest.get("evidence", [])]


def build_feedback_prompt(candidate_run_id: str, config_path: str | Path | None = None) -> str:
    """Build the neutral human prompt asking for behavioral feedback on the paired candidate-vs-incumbent review."""
    manifest, candidate_run_dir, _qualitative_config = load_manifest(candidate_run_id, config_path)
    _require_awaiting_feedback(candidate_run_dir, candidate_run_id)
    return (
        "Please review the paired controller evidence report identified by the current review in run.json.\n\n"
        f"Candidate and Incumbent were evaluated under goal version {int(manifest['goal_version'])} "
        "using paired validation examples with the same initial states and disturbances.\n"
        "Allowed overall answers: candidate_better, incumbent_better, mixed, similar, or difficult_to_judge.\n\n"
        "Describe visible behavior and preferences in natural language; include evidence IDs or times only "
        "if useful. Say which controller you prefer on any relevant behavioral axis, whether priorities or "
        "trade-offs should change, and whether additional evidence is needed."
    )


def _common_schema_notes() -> list[str]:
    return [
        "Store the exact human response separately in raw feedback markdown.",
        "Use empty lists for absent observations, axis judgments, goal updates, or requested evidence.",
        "Keep agent hypotheses in agent_interpretations, never in observations.",
    ]


def build_feedback_schema(candidate_run_id: str, config_path: str | Path | None = None) -> dict[str, Any]:
    """Build the structured-feedback JSON schema and a prefilled template for a candidate review."""
    manifest, _candidate_run_dir, qualitative_config = load_manifest(candidate_run_id, config_path)
    runs_path = campaign_path(qualitative_config, "runs_dir")
    example_evidence_id = ""
    if manifest.get("evidence"):
        example_evidence_id = str(manifest["evidence"][0]["evidence_id"])
    template = {
        "feedback_id": next_feedback_id(runs_path),
        "run_id": str(manifest["candidate_run"]),
        "goal_version": int(manifest["goal_version"]),
        "incumbent_run": str(manifest["incumbent_run"]),
        "candidate_run": str(manifest["candidate_run"]),
        "overall_judgment": "difficult_to_judge",
        "axis_judgments": [],
        "observations": [],
        "goal_updates": [],
        "requested_evidence": [],
        "human_confidence": "medium",
        "agent_interpretations": [],
        "needs_confirmation": True,
        "confirmed": False,
    }
    example_preferred_label = "candidate"
    example_preferred_run = str(manifest["candidate_run"])
    example_observation_subject = "Candidate"
    if "review_revision" in manifest:
        template["review_revision"] = manifest["review_revision"]
    example_axis = {
        "axis": "smoothness",
        "preferred_label": example_preferred_label,
        "preferred_run": example_preferred_run,
        "strength": "medium",
        "evidence_refs": [{"evidence_id": example_evidence_id, "time_seconds": 1.5}]
        if example_evidence_id
        else [],
        "observation": f"{example_observation_subject} is smoother during the recovery.",
    }
    return {
        "schema": {
            "feedback_type": "candidate_comparison",
            "required_keys": sorted(REQUIRED_FEEDBACK_KEYS),
            "optional_keys": ["review_revision"],
            "allowed_values": {
                "overall_judgment": sorted(ALLOWED_OVERALL_JUDGMENTS),
                "axis_judgments[].preferred_label": sorted(ALLOWED_PREFERRED_LABELS),
                "axis_judgments[].strength": sorted(ALLOWED_STRENGTHS),
                "human_confidence": sorted(ALLOWED_CONFIDENCE),
            },
            "notes": _common_schema_notes()
            + [
                "Do not invent axis-level strength or evidence refs when the human only gave an overall judgment.",
                "Set needs_confirmation=true and confirmed=false when the structured interpretation needs clarification.",
            ],
            "example_axis_judgment": example_axis,
        },
        "template": template,
    }


# ---------------------------------------------------------------------------
# Candidate feedback validation helpers
# ---------------------------------------------------------------------------

def _validate_evidence_refs(refs: list[Any], evidence_ids: set[str], context: str) -> None:
    for ref in refs:
        if not isinstance(ref, dict):
            raise ValueError(f"{context} evidence_refs entries must be mappings.")
        evidence_id = str(ref.get("evidence_id", ""))
        if evidence_id not in evidence_ids:
            raise ValueError(f"Unknown evidence_id {evidence_id!r} in {context}.")
        if "time_seconds" in ref and float(ref["time_seconds"]) < 0.0:
            raise ValueError(f"{context} time_seconds must be nonnegative.")


def _preferred_run_for_label(
    label: str,
    *,
    candidate_run: str,
    incumbent_run: str,
) -> str | None:
    if label in {"none", "mixed"}:
        return None
    if label == "candidate":
        return candidate_run
    return incumbent_run


def validate_structured_feedback(
    payload: dict[str, Any],
    *,
    manifest: dict[str, Any],
    expected_feedback_id: str | None = None,
) -> dict[str, Any]:
    """Validate structured candidate feedback against the manifest: identity, allowed values, axis judgments, and evidence refs."""
    payload = dict(payload)
    payload.setdefault("human_confidence", "medium")
    if "review_revision" in payload and payload["review_revision"] != manifest.get("review_revision"):
        raise ValueError("feedback review_revision does not match manifest.")
    missing = sorted(REQUIRED_FEEDBACK_KEYS - set(payload))
    if missing:
        raise ValueError(f"Structured feedback is missing required keys: {missing}")
    if expected_feedback_id is not None and payload["feedback_id"] != expected_feedback_id:
        raise ValueError("feedback_id does not match the next expected feedback ID.")
    parse_run_id(str(payload["run_id"]))
    parse_run_id(str(payload["candidate_run"]))
    parse_run_id(str(payload["incumbent_run"]))
    if str(payload["run_id"]) != str(manifest["candidate_run"]):
        raise ValueError("run_id must match the candidate run being reviewed.")
    if str(payload["candidate_run"]) != str(manifest["candidate_run"]):
        raise ValueError("candidate_run does not match manifest.")
    if str(payload["incumbent_run"]) != str(manifest["incumbent_run"]):
        raise ValueError("incumbent_run does not match manifest.")
    if int(payload["goal_version"]) != int(manifest["goal_version"]):
        raise ValueError("goal_version does not match manifest.")

    if payload["overall_judgment"] not in ALLOWED_OVERALL_JUDGMENTS:
        raise ValueError(f"Invalid overall_judgment {payload['overall_judgment']!r}.")
    if payload["human_confidence"] not in ALLOWED_CONFIDENCE:
        raise ValueError(f"Invalid human_confidence {payload['human_confidence']!r}.")
    if not isinstance(payload["needs_confirmation"], bool) or not isinstance(payload["confirmed"], bool):
        raise ValueError("needs_confirmation and confirmed must be booleans.")

    evidence_ids = set(manifest_evidence_ids(manifest))
    for index, axis in enumerate(require_list(payload, "axis_judgments")):
        if not isinstance(axis, dict):
            raise ValueError("axis_judgments entries must be mappings.")
        preferred_label = str(axis.get("preferred_label", ""))
        if preferred_label not in ALLOWED_PREFERRED_LABELS:
            raise ValueError(f"Invalid preferred_label {preferred_label!r}.")
        if axis.get("strength") not in ALLOWED_STRENGTHS:
            raise ValueError(f"Invalid strength in axis_judgments[{index}].")
        preferred_run = axis.get("preferred_run")
        expected_run = _preferred_run_for_label(
            preferred_label,
            candidate_run=str(manifest["candidate_run"]),
            incumbent_run=str(manifest["incumbent_run"]),
        )
        if expected_run is None:
            if preferred_run not in {None, "", "none", "mixed"}:
                raise ValueError(f"preferred_run must be empty for preferred_label={preferred_label!r}.")
        elif str(preferred_run) != expected_run:
            raise ValueError("preferred_run does not match preferred_label.")
        if "observation" in axis and not isinstance(axis["observation"], str):
            raise ValueError("axis judgment observation must be a string.")
        _validate_evidence_refs(list(axis.get("evidence_refs", [])), evidence_ids, f"axis_judgments[{index}]")

    observations = require_list(payload, "observations")
    if not all(isinstance(item, str) for item in observations):
        raise ValueError("observations must contain only human observation strings.")
    for observation in observations:
        if observation.lower().startswith(("agent interpretation:", "hypothesis:")):
            raise ValueError("Agent interpretations must not be stored as human observations.")

    for index, requested in enumerate(require_list(payload, "requested_evidence")):
        if not isinstance(requested, dict):
            raise ValueError("requested_evidence entries must be mappings.")
        if "evidence_refs" in requested:
            _validate_evidence_refs(list(requested["evidence_refs"]), evidence_ids, f"requested_evidence[{index}]")

    require_list(payload, "goal_updates")
    require_list(payload, "agent_interpretations")
    return payload


# ---------------------------------------------------------------------------
# Candidate feedback storage commands
# ---------------------------------------------------------------------------

def store_feedback(
    *,
    candidate_run_id: str,
    raw_feedback_file: str | Path,
    structured_feedback_file: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and persist a candidate's raw and structured feedback, appending the event and marking the run feedback-recorded."""
    manifest, candidate_run_dir, qualitative_config = load_manifest(candidate_run_id, config_path)
    raw_target = _records.raw_feedback_record(candidate_run_dir)
    structured_target = _records.feedback_record(candidate_run_dir)
    _reject_managed_feedback_inputs(
        raw_feedback_file=raw_feedback_file,
        structured_feedback_file=structured_feedback_file,
        managed_outputs={
            "candidate raw feedback": raw_target,
            "candidate structured feedback": structured_target,
        },
    )
    supplied_payload = read_json_object(structured_feedback_file)
    supplied_payload.setdefault("human_confidence", "medium")
    raw_text = Path(raw_feedback_file).read_text(encoding="utf-8")
    supplied_feedback_id = str(supplied_payload.get("feedback_id", ""))
    _records._identifier(supplied_feedback_id, _records.FEEDBACK_ID)
    runs_path = campaign_path(qualitative_config, "runs_dir")
    next_feedback_id(runs_path)  # Validate campaign-wide identity uniqueness on retries too.
    supplied_event_dir = candidate_run_dir / "feedback_events" / supplied_feedback_id
    if (supplied_event_dir / "feedback.json").exists() and (supplied_event_dir / "raw.md").exists():
        if read_json_object(supplied_event_dir / "feedback.json") == supplied_payload and (supplied_event_dir / "raw.md").read_text(encoding="utf-8") == raw_text:
            state = read_run_state(candidate_run_dir / "run.json")
            if state.get("status") == "awaiting_feedback" and state.get("current_feedback_id") != supplied_feedback_id:
                if supplied_payload.get("review_revision") != manifest.get("review_revision"):
                    raise ValueError("Stale review revision on feedback recovery.")
                state["current_feedback_id"] = supplied_feedback_id
                state.pop("current_decision_feedback_id", None)
                _mark_feedback_recorded(candidate_run_dir=candidate_run_dir, run_state=state,
                                        feedback_id=supplied_feedback_id, raw_feedback_path=supplied_event_dir / "raw.md",
                                        structured_feedback_path=supplied_event_dir / "feedback.json")
            return {
                "status": "already_stored",
                "feedback_id": supplied_feedback_id,
                "raw_feedback_path": str(supplied_event_dir / "raw.md"),
                "structured_feedback_path": str(supplied_event_dir / "feedback.json"),
            }
        raise RuntimeError(f"Feedback event ID was reused with different content: {supplied_feedback_id}")
    run_state = _require_awaiting_feedback(candidate_run_dir, candidate_run_id)
    feedback_id = next_feedback_id(runs_path)
    payload = validate_structured_feedback(
        supplied_payload,
        manifest=manifest,
        expected_feedback_id=feedback_id,
    )

    event_dir = candidate_run_dir / "feedback_events" / feedback_id
    event_raw = event_dir / "raw.md"
    event_json = event_dir / "feedback.json"
    _records.store_feedback_event(candidate_run_dir, feedback_id, payload, raw_text)
    run_state["current_feedback_id"] = feedback_id
    run_state.pop("current_decision_feedback_id", None)
    _mark_feedback_recorded(
        candidate_run_dir=candidate_run_dir,
        run_state=run_state,
        feedback_id=feedback_id,
        raw_feedback_path=event_raw,
        structured_feedback_path=event_json,
    )
    return {
        "status": "stored",
        "feedback_id": feedback_id,
        "raw_feedback_path": str(event_raw),
        "structured_feedback_path": str(event_json),
    }


BASELINE_REQUIRED_KEYS = frozenset(
    {
        "feedback_id",
        "feedback_type",
        "run_id",
        "goal_version",
        "observations",
        "desirable_behaviors",
        "undesirable_behaviors",
        "priority_or_tradeoff_updates",
        "requested_evidence",
        "human_confidence",
        "agent_interpretations",
        "goal_updates",
        "confirmed",
    }
)


# ---------------------------------------------------------------------------
# Baseline feedback schema and validation helpers
# ---------------------------------------------------------------------------

def build_baseline_feedback_schema(
    baseline_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the baseline structured-feedback JSON schema and a prefilled template for run_000."""
    parse_run_id(baseline_run_id)
    if baseline_run_id != "run_000":
        raise RuntimeError("Baseline feedback schema is only available for run_000.")
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    run_dir = campaign_path(qualitative_config, "runs_dir") / baseline_run_id
    run_state = read_run_state(run_dir / "run.json")
    runs_path = campaign_path(qualitative_config, "runs_dir")
    return {
        "schema": {
            "feedback_type": "baseline",
            "required_keys": sorted(BASELINE_REQUIRED_KEYS),
            "allowed_values": {"human_confidence": sorted(ALLOWED_CONFIDENCE)},
            "notes": _common_schema_notes(),
        },
        "template": {
            "feedback_id": next_feedback_id(runs_path),
            "feedback_type": "baseline",
            "run_id": baseline_run_id,
            "goal_version": int(run_state.get("goal_version", 1)),
            "observations": [],
            "desirable_behaviors": [],
            "undesirable_behaviors": [],
            "priority_or_tradeoff_updates": [],
            "requested_evidence": [],
            "human_confidence": "medium",
            "agent_interpretations": [],
            "goal_updates": [],
            "confirmed": True,
        },
    }


def validate_baseline_feedback(payload: dict[str, Any], *, expected_feedback_id: str, run_state: dict[str, Any]) -> dict[str, Any]:
    """Validate baseline structured feedback: required keys, identity, allowed values, and observation/interpretation separation."""
    payload = dict(payload)
    payload.setdefault("human_confidence", "medium")
    missing = sorted(BASELINE_REQUIRED_KEYS - set(payload))
    if missing:
        raise ValueError(f"Baseline feedback is missing required keys: {missing}")
    if payload["feedback_id"] != expected_feedback_id:
        raise ValueError("feedback_id does not match the next expected feedback ID.")
    if payload["feedback_type"] != "baseline":
        raise ValueError("Baseline feedback_type must be 'baseline'.")
    if str(payload["run_id"]) != str(run_state.get("run_id")):
        raise ValueError("Baseline feedback run_id does not match run.json.")
    if int(payload["goal_version"]) != int(run_state.get("goal_version", -1)):
        raise ValueError("Baseline feedback goal_version does not match run.json.")
    for key in (
        "observations",
        "desirable_behaviors",
        "undesirable_behaviors",
        "priority_or_tradeoff_updates",
        "requested_evidence",
        "agent_interpretations",
        "goal_updates",
    ):
        if not isinstance(payload[key], list):
            raise ValueError(f"Baseline {key} must be a list.")
    if payload["human_confidence"] not in ALLOWED_CONFIDENCE:
        raise ValueError("Invalid baseline human_confidence.")
    if payload["confirmed"] is not True:
        raise ValueError("Baseline feedback must be explicitly confirmed.")
    return dict(payload)


def _baseline_feedback_journal_text(
    *,
    baseline_run_id: str,
    feedback_id: str,
    run_state: dict[str, Any],
    raw_feedback_path: Path,
    structured_feedback_path: Path,
    base_dir: Path,
) -> str:
    report_path = run_state.get("baseline_review_report_path")
    artifacts = [
        f"structured={journal_path(structured_feedback_path, base_dir=base_dir)}",
        f"raw={journal_path(raw_feedback_path, base_dir=base_dir)}",
    ]
    if report_path:
        artifacts.append(f"report={journal_path(report_path, base_dir=base_dir)}")
    lines = [
        f"## {baseline_run_id} - baseline feedback",
        "",
        f"- **Changed:** Recorded baseline feedback for {baseline_run_id} under goal version {int(run_state.get('goal_version', 0))}.",
        "- **Hypothesis:** Human baseline feedback establishes the initial behavioral priorities for candidate search.",
        f"- **Result:** Baseline incumbent remains {baseline_run_id}.",
        f"- **Feedback:** {feedback_id}. Evidence: " + ", ".join(artifacts) + ".",
        "- **Decision:** Keep the baseline as incumbent unless the feedback requests a goal update.",
        "- **Next:** Resolve any requested goal update before preparing the first candidate; otherwise continue with candidate proposals.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Baseline feedback storage commands
# ---------------------------------------------------------------------------

def store_baseline_feedback(
    *,
    baseline_run_id: str,
    raw_feedback_file: str | Path,
    structured_feedback_file: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and persist the baseline run's raw and structured feedback, appending the event, doesn't duplicate by feedback ID."""
    parse_run_id(baseline_run_id)
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    run_dir = campaign_path(qualitative_config, "runs_dir") / baseline_run_id
    run_state = read_run_state(run_dir / "run.json")
    if baseline_run_id != "run_000":
        raise RuntimeError("Baseline feedback can only be stored for run_000.")
    canonical_raw_path = _records.raw_feedback_record(run_dir)
    canonical_feedback_path = _records.feedback_record(run_dir)
    _reject_managed_feedback_inputs(
        raw_feedback_file=raw_feedback_file,
        structured_feedback_file=structured_feedback_file,
        managed_outputs={
            "baseline raw feedback": canonical_raw_path,
            "baseline structured feedback": canonical_feedback_path,
        },
    )
    supplied_payload = read_json_object(structured_feedback_file)
    supplied_payload.setdefault("human_confidence", "medium")
    supplied_payload.setdefault("candidate_run", baseline_run_id)
    supplied_payload.setdefault("incumbent_run", baseline_run_id)
    raw_text = Path(raw_feedback_file).read_text(encoding="utf-8")
    supplied_id = str(supplied_payload.get("feedback_id", ""))
    _records._identifier(supplied_id, _records.FEEDBACK_ID)
    next_feedback_id(campaign_path(qualitative_config, "runs_dir"))
    existing_dir = run_dir / "feedback_events" / supplied_id
    already_stored = (existing_dir / "feedback.json").exists() and (existing_dir / "raw.md").exists()
    if already_stored:
        if read_json_object(existing_dir / "feedback.json") != supplied_payload or (existing_dir / "raw.md").read_text(encoding="utf-8") != raw_text:
            raise RuntimeError(f"Feedback event ID was reused with different content: {supplied_id}")
        payload = supplied_payload
        feedback_id = supplied_id
        event_dir = existing_dir
    else:
        if str(run_state.get("status")) != "awaiting_baseline_feedback":
            raise RuntimeError("Baseline must be awaiting_baseline_feedback before feedback can be stored.")
        runs_path = campaign_path(qualitative_config, "runs_dir")
        feedback_id = next_feedback_id(runs_path)
        payload = validate_baseline_feedback(supplied_payload, expected_feedback_id=feedback_id, run_state=run_state)
        event_dir = run_dir / "feedback_events" / feedback_id
        _records.store_feedback_event(run_dir, feedback_id, payload, raw_text)
    run_state["current_feedback_id"] = feedback_id
    next_state = append_run_status(
        run_dir / "run.json",
        run_state,
        "baseline_feedback_recorded",
        {
            "baseline_feedback_id": feedback_id,
            "baseline_feedback_path": str((event_dir / "feedback.json").relative_to(run_dir)),
        },
        allow_overwrite=True,
    )
    search_journal_path = campaign_path(qualitative_config, "search_journal_path")
    append_journal_entry(
        search_journal_path,
        _baseline_feedback_journal_text(
            baseline_run_id=baseline_run_id,
            feedback_id=feedback_id,
            run_state=next_state,
            raw_feedback_path=event_dir / "raw.md",
            structured_feedback_path=event_dir / "feedback.json",
            base_dir=search_journal_path.parent,
        ),
        event_id=f"baseline_feedback_{feedback_id}",
    )
    if payload["goal_updates"]:
        baseline_decision = {
            "decision_id": f"decision_{feedback_id}",
            "candidate_run": baseline_run_id,
            "previous_incumbent_run": baseline_run_id,
            "post_decision_incumbent_run": baseline_run_id,
            "feedback_id": feedback_id,
            "goal_version": int(payload["goal_version"]),
            "controller_decision": "baseline",
            "human_decision": "baseline",
            "goal_changed": True,
            "promotes_candidate": False,
        }
        baseline_decision_event_path = run_dir / "decision_events" / f"{feedback_id}.json"
        if baseline_decision_event_path.exists():
            existing = read_json_object(baseline_decision_event_path)
            if any(existing.get(key) != value for key, value in baseline_decision.items()):
                raise RuntimeError("Baseline decision retry conflicts with the applied outcome.")
        else:
            write_json_guarded(baseline_decision_event_path, baseline_decision,
                               message=f"Refusing to overwrite existing decision: {baseline_decision_event_path}")
        next_state["current_decision_feedback_id"] = feedback_id
        atomic_write_json(run_dir / "run.json", next_state)
    return {"status": "already_stored" if already_stored else "stored", "feedback_id": feedback_id, "baseline_feedback_path": str(event_dir / "feedback.json")}


def build_baseline_feedback_prompt(baseline_run_id: str, config_path: str | Path | None = None) -> str:
    """Return the archived baseline feedback prompt text for run_000."""
    parse_run_id(baseline_run_id)
    if baseline_run_id != "run_000":
        raise RuntimeError("Baseline feedback prompt is only available for run_000.")
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    run_dir = campaign_path(qualitative_config, "runs_dir") / baseline_run_id
    prompt_path = run_dir / "baseline_feedback_prompt.md"
    if not prompt_path.exists():
        raise RuntimeError(f"Missing baseline feedback prompt: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture and validate qualitative human feedback.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--candidate-run", help="Candidate run ID, e.g. run_001.")
    target.add_argument("--baseline-run", help="Baseline run ID (run_000).")
    parser.add_argument("--print-prompt", action="store_true", help="Print the standard human feedback prompt.")
    parser.add_argument("--print-schema", action="store_true", help="Print a structured feedback JSON schema and template.")
    parser.add_argument("--raw-feedback-file", default=None, help="Path to exact raw human response markdown.")
    parser.add_argument("--structured-feedback-file", default=None, help="Path to structured feedback JSON.")
    return parser.parse_args()


def main() -> dict[str, Any] | str:
    """CLI entry point: print the feedback prompt or schema, or validate and store submitted feedback, for a candidate or baseline run."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    capture_requested = args.raw_feedback_file is not None or args.structured_feedback_file is not None
    requested_actions = int(bool(args.print_prompt)) + int(bool(args.print_schema)) + int(capture_requested)
    if requested_actions != 1:
        raise RuntimeError("Specify exactly one of --print-prompt, --print-schema, or both feedback files.")
    if args.baseline_run is not None:
        if args.print_prompt:
            prompt = build_baseline_feedback_prompt(str(args.baseline_run), config_path=args.config)
            print(prompt)
            return prompt
        if args.print_schema:
            schema = build_baseline_feedback_schema(str(args.baseline_run), config_path=args.config)
            print(json.dumps(schema, indent=2, allow_nan=False))
            return schema
        if args.raw_feedback_file is None or args.structured_feedback_file is None:
            raise RuntimeError("Baseline feedback requires both feedback files.")
        result = store_baseline_feedback(
            baseline_run_id=str(args.baseline_run),
            raw_feedback_file=args.raw_feedback_file,
            structured_feedback_file=args.structured_feedback_file,
            config_path=args.config,
        )
        from campaign.utils.cli import bind_config_commands
        result = bind_config_commands(result, args.config)
        print(json.dumps(result, indent=2, allow_nan=False))
        return result
    if args.print_prompt:
        prompt = build_feedback_prompt(str(args.candidate_run), config_path=args.config)
        print(prompt)
        return prompt
    if args.print_schema:
        schema = build_feedback_schema(str(args.candidate_run), config_path=args.config)
        print(json.dumps(schema, indent=2, allow_nan=False))
        return schema
    if args.raw_feedback_file is None or args.structured_feedback_file is None:
        raise RuntimeError("Both --raw-feedback-file and --structured-feedback-file are required.")
    result = store_feedback(
        candidate_run_id=str(args.candidate_run),
        raw_feedback_file=args.raw_feedback_file,
        structured_feedback_file=args.structured_feedback_file,
        config_path=args.config,
    )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
