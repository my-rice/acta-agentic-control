"""Protocol cache I/O and campaign directory/reset operations."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from campaign.utils import (
    atomic_write_text,
    load_minimal_yaml,
    read_json as load_json,
    require_explicit_config_path,
    atomic_write_json,
)
from campaign.utils.paths import campaign_working_dir, goal_snapshots_dir, pending_proposal_path, stored_path


def save_config(config: dict[str, Any]) -> None:
    base_path = Path(config["base_path"])
    base_path.mkdir(parents=True, exist_ok=True)
    atomic_write_json(base_path / "config_params_general.json", config)


def load_config(base_path: str | Path) -> dict[str, Any]:
    root = Path(base_path)
    path = root / "config_params_general.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached config: {path}. Run `python prepare.py` first.")
    config = load_json(path)
    for key in ("xml_path", "base_system_config_path", "base_path", "checkpoint_path", "eval_path", "log_dir",
                "generated_config_dir"):
        config[key] = str(stored_path(config[key]))
    return config


def _prepare_directory(path: Path, *, force: bool) -> None:
    if path.exists():
        if force:
            shutil.rmtree(path)
        elif any(path.iterdir()):
            raise RuntimeError(f"Refusing to delete existing output directory {path}. "
                               "Use --force only when starting a new campaign.")
    path.mkdir(parents=True, exist_ok=True)


def _qualitative_path(config: dict[str, Any], key: str, *, base_dir: Path) -> Path:
    from campaign.utils.paths import campaign_path
    return campaign_path(config, key, script_dir=base_dir)


def reset_qualitative_campaign_state(*, force: bool, config_path: str | Path | None = None) -> None:
    """Reset campaign state (runs, incumbents, feedback, goals, ledgers) to a fresh-branch baseline; only acts under force=True."""
    if not force:
        return
    resolved_config_path = require_explicit_config_path(config_path)
    if not resolved_config_path.exists():
        return
    config = load_minimal_yaml(resolved_config_path)
    if not config or "paths" not in config:
        return
    experiment_dir = resolved_config_path.parent

    for key in ("runs_dir", "incumbents_dir", "feedback_dir"):
        _prepare_directory(_qualitative_path(config, key, base_dir=experiment_dir), force=True)

    if "goals_path" in config["paths"]:
        goals_path = _qualitative_path(config, "goals_path", base_dir=experiment_dir)
        initial_goals_path = experiment_dir / "goals.initial.yaml"
        if not initial_goals_path.exists():
            raise FileNotFoundError(f"Missing version-controlled initial goals template: {initial_goals_path}")
        atomic_write_text(goals_path, initial_goals_path.read_text(encoding="utf-8"))
        if "pending_proposal_path" not in config["paths"]:
            (goals_path.parent / "pending_proposal.md").unlink(missing_ok=True)
        goal_snapshots = goal_snapshots_dir(config, script_dir=experiment_dir)
        if goal_snapshots.exists():
            shutil.rmtree(goal_snapshots)
    pending_proposal_path(config, script_dir=experiment_dir).unlink(missing_ok=True)
    draft_dir = campaign_working_dir(config, script_dir=experiment_dir) if "working_dir" in config["paths"] else experiment_dir
    (draft_dir / "proposal.md").unlink(missing_ok=True)

    if "preference_extensions_path" in config["paths"]:
        atomic_write_text(_qualitative_path(config, "preference_extensions_path", base_dir=experiment_dir), "")
    atomic_write_text(_qualitative_path(config, "results_path", base_dir=experiment_dir), (
        "iteration\tcommit\tgoal_version\tincumbent_run\tguardrail_status\t"
        "human_decision\tfeedback_id\tval_benchmark_score\tval_mean_cost\tdescription\n"
    ))
    atomic_write_text(
        _qualitative_path(config, "search_journal_path", base_dir=experiment_dir),
        (
            "# Qualitative Search Journal\n\n"
            "Compact research log for qualitative controller search. Entries use bold Changed, Hypothesis, "
            "Result, Feedback, Decision, and Next labels, with artifact links kept to the evidence needed for review.\n"
        ),
    )
