from __future__ import annotations

from campaign.utils import records as _records

import argparse
import json
from pathlib import Path
from typing import Any

from campaign.utils import (
    append_journal_entry,
    atomic_write_text,
    append_results_row,
    assert_configured_paths_are_not_test_outputs,
    build_incumbent_pointer,
    campaign_path,
    configured_archive_folds,
    current_goal_version,
    incumbent_path,
    journal_path,
    load_goals,
    load_qualitative_config,
    next_run_id,
    read_json_object,
    read_run_state,
    require_explicit_config_path,
    resolve_cli_config_path,
    write_incumbent_pointer,
)


BASELINE_RUN_ID = "run_000"
BASELINE_GOAL_VERSION = 1



# ---------------------------------------------------------------------------
# Campaign loading and readiness helpers
# ---------------------------------------------------------------------------

def load_campaign(config_path: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    goals = load_goals(campaign_path(qualitative_config, "goals_path"))
    return qualitative_config, goals


def check_ready(
    *,
    config_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Check that a fresh campaign is ready for its first baseline run (goal_version 1, no incumbent, next run is run_000)."""
    qualitative_config, goals = load_campaign(config_path)
    goal_version = current_goal_version(goals)
    if goal_version != BASELINE_GOAL_VERSION:
        raise RuntimeError(f"Baseline initialization requires goal_version 1, got {goal_version}.")

    assert_configured_paths_are_not_test_outputs(qualitative_config)

    runs_dir = campaign_path(qualitative_config, "runs_dir")
    feedback_dir = campaign_path(qualitative_config, "feedback_dir")
    incumbents_dir = campaign_path(qualitative_config, "incumbents_dir")
    for path in (runs_dir, feedback_dir, incumbents_dir):
        path.mkdir(parents=True, exist_ok=True)

    current_incumbent = incumbents_dir / "current.json"
    goal_incumbent = incumbent_path(incumbents_dir, BASELINE_GOAL_VERSION)
    existing_incumbents = [path for path in (current_incumbent, goal_incumbent) if path.exists()]
    if existing_incumbents and not force:
        raise RuntimeError(
            "Refusing to initialize baseline with existing incumbent pointers: "
            + ", ".join(str(path) for path in existing_incumbents)
        )

    next_id = next_run_id(runs_dir)
    if next_id != BASELINE_RUN_ID:
        raise RuntimeError(f"Baseline campaign must start with {BASELINE_RUN_ID}; next run would be {next_id}.")

    return {
        "status": "ready",
        "goal_version": goal_version,
        "next_run_id": next_id,
        "runs_dir": str(runs_dir),
        "incumbents_dir": str(incumbents_dir),
        "feedback_dir": str(feedback_dir),
    }


# ---------------------------------------------------------------------------
# Baseline validation and feedback helpers
# ---------------------------------------------------------------------------

def _validate_baseline_run(
    run_dir: Path,
    qualitative_config: dict[str, Any],
) -> dict[str, Any]:
    run_state = read_run_state(run_dir / "run.json")
    if run_state.get("run_id") != BASELINE_RUN_ID:
        raise RuntimeError(f"Baseline run.json must have run_id {BASELINE_RUN_ID}.")
    if int(run_state.get("goal_version", -1)) != BASELINE_GOAL_VERSION:
        raise RuntimeError("Baseline run must belong to goal_version 1.")
    if run_state.get("status") != "evaluated":
        raise RuntimeError("Baseline run must be evaluated before promotion.")
    if run_state.get("guardrail_status") != "pass":
        raise RuntimeError("Baseline run guardrail_status must be pass before promotion.")

    guardrails_path = run_dir / "guardrails.json"
    if not guardrails_path.exists():
        raise RuntimeError(f"Missing guardrail result: {guardrails_path}")
    guardrails = read_json_object(guardrails_path)
    if guardrails.get("status") != "pass":
        raise RuntimeError("Baseline guardrails.json must report pass before promotion.")

    expected_folds = configured_archive_folds(qualitative_config)
    missing_checkpoints = [
        str(run_dir / "folds" / fold / "controller.eqx")
        for fold in expected_folds
        if not (run_dir / "folds" / fold / "controller.eqx").exists()
    ]
    if missing_checkpoints:
        raise RuntimeError("Baseline run is missing fold checkpoints: " + ", ".join(missing_checkpoints))

    return run_state


def baseline_feedback_prompt(evidence_report_path: str | Path | None = None) -> str:
    """Build the neutral human prompt for recording baseline behavior and priorities."""
    lines = [
        "# Baseline Feedback Prompt",
        "",
    ]
    if evidence_report_path is not None:
        lines.extend([
            f"Review the baseline evidence report: {evidence_report_path}",
            "",
        ])
    else:
        lines.extend([
            "Review the baseline evidence for `run_000` and record:",
            "",
        ])
    lines.extend([
        "Describe visible behavior and priorities in natural language; include evidence IDs or times only if useful.",
        "",
        "- undesirable visible behavior",
        "- desirable visible behavior",
        "- important trade-offs",
        "- missing evidence",
        "- initial behavior priorities",
        "",
        "Do not use held-out test data during baseline feedback.",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Baseline promotion helpers
# ---------------------------------------------------------------------------

def promote_baseline_run(
    *,
    run_id: str,
    config_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Promote the validated baseline run (run_000) as the initial incumbent for goal_version 1."""
    if run_id != BASELINE_RUN_ID:
        raise RuntimeError(f"Baseline initialization can only promote {BASELINE_RUN_ID}, got {run_id}.")

    qualitative_config, goals = load_campaign(config_path)
    if current_goal_version(goals) != BASELINE_GOAL_VERSION:
        raise RuntimeError("Baseline promotion requires goal_version 1.")
    assert_configured_paths_are_not_test_outputs(qualitative_config)

    runs_dir = campaign_path(qualitative_config, "runs_dir")
    incumbents_dir = campaign_path(qualitative_config, "incumbents_dir")
    results_path = campaign_path(qualitative_config, "results_path")
    search_journal_path = campaign_path(qualitative_config, "search_journal_path")

    existing_incumbents = [
        path for path in (incumbents_dir / "current.json", incumbent_path(incumbents_dir, BASELINE_GOAL_VERSION))
        if path.exists()
    ]
    if existing_incumbents and not force:
        raise RuntimeError(
            "Refusing to overwrite existing incumbent pointers: "
            + ", ".join(str(path) for path in existing_incumbents)
        )

    run_dir = runs_dir / run_id
    run_state = _validate_baseline_run(run_dir, qualitative_config)
    expected_folds = configured_archive_folds(qualitative_config)
    pointer = build_incumbent_pointer(
        run_dir=run_dir,
        run_id=run_id,
        goal_version=BASELINE_GOAL_VERSION,
        expected_folds=expected_folds,
        run_state=run_state,
        require_checkpoints=False,
    )
    write_incumbent_pointer(pointer, incumbents_dir, expected_folds=expected_folds)

    feedback_id = "feedback_0000"
    append_results_row(
        results_path,
        {
            "iteration": 0,
            "commit": str(run_state["commit"]),
            "goal_version": BASELINE_GOAL_VERSION,
            "incumbent_run": run_id,
            "guardrail_status": "pass",
            "human_decision": "baseline",
            "feedback_id": feedback_id,
            "val_benchmark_score": run_state.get("validation_benchmark_score_mean", "NA"),
            "val_mean_cost": run_state.get("validation_mean_cost_mean", "NA"),
            "description": "initial qualitative baseline incumbent",
        },
    )
    append_journal_entry(
        search_journal_path,
        (
            f"## {run_id} - baseline initialization\n\n"
            f"- **Changed:** Promoted {run_id} as the initial incumbent for goal version 1.\n"
            "- **Hypothesis:** The baseline gives the first qualitative reference for visible controller behavior.\n"
            f"- **Result:** Guardrails passed; validation benchmark={run_state.get('validation_benchmark_score_mean', 'NA')}, "
            f"mean cost={run_state.get('validation_mean_cost_mean', 'NA')}.\n"
            f"- **Feedback:** Pending baseline feedback. Evidence: run={journal_path(run_dir / 'run.json', base_dir=search_journal_path.parent)}, "
            f"guardrails={journal_path(run_dir / 'guardrails.json', base_dir=search_journal_path.parent)}.\n"
            "- **Decision:** Baseline promotion recorded as feedback_0000.\n"
            "- **Next:** Package baseline evidence and collect baseline feedback before preparing run_001."
        ),
        event_id="baseline_initialization_run_000",
    )

    prompt_path = run_dir / "baseline_feedback_prompt.md"
    if force or not prompt_path.exists():
        report_path = _records.review_directory(run_dir) / "report.md"
        atomic_write_text(prompt_path, baseline_feedback_prompt(report_path if report_path.exists() else None))

    return {
        "status": "promoted",
        "run_id": run_id,
        "goal_version": BASELINE_GOAL_VERSION,
        "incumbent_path": str(incumbent_path(incumbents_dir, BASELINE_GOAL_VERSION)),
        "current_incumbent_path": str(incumbents_dir / "current.json"),
        "feedback_prompt_path": str(prompt_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Initialize the qualitative baseline campaign state.")
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    parser.add_argument("--force", action="store_true", help="Allow controlled incumbent reinitialization.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-ready", action="store_true", help="Check readiness for the first baseline run.")
    action.add_argument("--promote-run", metavar="RUN_ID", help="Promote a valid baseline archive as incumbent.")
    return parser.parse_args()


def main() -> dict[str, Any]:
    """CLI entry point: check baseline readiness or promote the baseline run as the initial incumbent."""
    args = parse_args()
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))
    if args.check_ready:
        result = check_ready(config_path=args.config, force=bool(args.force))
    else:
        result = promote_baseline_run(
            run_id=str(args.promote_run),
            config_path=args.config,
            force=bool(args.force),
        )
    from campaign.utils.cli import bind_config_commands
    result = bind_config_commands(result, args.config)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
