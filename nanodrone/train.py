"""Train and evaluate one candidate, archive its results, and report guardrails without selecting an incumbent."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

import prepare
from campaign import workflow
from model import candidate_description, load_candidate_config
from campaign.utils import (
    append_run_status,
    campaign_path,
    current_goal_version,
    load_goals,
    load_qualitative_config,
    metric_value,
    read_run_state,
    resolve_cli_config_path,
    next_run_id,
    validate_protocol_against_prepare,
    atomic_write_json,
    write_run_state,
)
from campaign.runtime import configure_training_environment, load_pbc_train_module, training_environment_log_line
from campaign.fold_runner import train_one_fold
from campaign.run_records import (
    SUMMARY_FILENAME,
    archive_candidate_run,
    apply_guardrails_to_archive,
    current_commit,
    create_initial_run_state,
    validate_resume_run_state,
    prepare_resume_run_state,
)



def summarize_folds(
    fold_results: list[dict[str, Any]],
    general_config: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate per-fold results into the run's validation summary (benchmark score, costs, candidate, folds)."""
    ranks = np.asarray([result["validation_rank"] for result in fold_results], dtype=np.float64)
    mean_rank = ranks.mean(axis=0).tolist()
    benchmark_scores = np.asarray(
        [result["validation_benchmark_score"] for result in fold_results],
        dtype=np.float64,
    )
    mean_costs = [
        metric_value(result["validation_summary"], "mean_cost", default=np.nan)
        for result in fold_results
    ]
    finite_mean_costs = [value for value in mean_costs if np.isfinite(value)]
    time_to_goal_values = [
        metric_value(result["validation_summary"], "mean_time_to_goal", default=np.nan)
        for result in fold_results
    ]
    finite_time_to_goal_values = [value for value in time_to_goal_values if np.isfinite(value)]
    return {
        "metric": "benchmark_score",
        "protocol": "multi_seed_validation",
        "ranking_rule": ["benchmark_score"],
        "validation_score_weights": dict(general_config["validation_score_weights"]),
        "validation_rank_mean": mean_rank,
        "validation_benchmark_score_mean": float(benchmark_scores.mean()),
        "validation_benchmark_score_std": float(benchmark_scores.std()),
        "validation_nonfinite_rollouts_mean": float(
            np.mean([
                metric_value(result["validation_summary"], "nonfinite_rollouts", default=np.nan)
                for result in fold_results
            ])
        ),
        "validation_mean_time_to_goal_mean": (
            float(np.mean(finite_time_to_goal_values)) if finite_time_to_goal_values else None
        ),
        "validation_mean_cost_mean": float(np.mean(finite_mean_costs)) if finite_mean_costs else None,
        "num_seed_runs": len(fold_results),
        "num_folds": len(fold_results),
        "validation_seeds_per_run": [
            list(result.get("validation_seeds", ())) for result in fold_results
        ],
        "validation_n_rollouts_per_seed": int(general_config["validation_n_rollouts"]),
        "candidate": dict(candidate),
        "candidate_description": candidate_description(candidate),
        "folds": fold_results,
    }


def load_or_prepare_config(
    config_path: str | Path | None = None,
) -> tuple[tuple[prepare.FoldSpec, ...], dict[str, Any]]:
    """Load the cached folds and general protocol config, running prepare.py first if the cache is missing."""
    expected = prepare.build_config_pars_general(config_path)
    base_path = expected["base_path"]
    try:
        folds, config = prepare.load_folds_and_config(base_path)
    except FileNotFoundError:
        prepare.main(config_path=config_path)
        folds, config = prepare.load_folds_and_config(base_path)
    _validate_cached_system_binding(config, expected)
    return folds, config


def _validate_cached_system_binding(
    general_config: dict[str, Any], expected: dict[str, Any]
) -> None:
    """Compare the cached binding with a source config already resolved by the caller."""
    stale_keys = [
        key
        for key in ("system_name", "xml_path", "base_system_config_path")
        if str(general_config.get(key)) != str(expected[key])
    ]
    if stale_keys:
        raise RuntimeError(
            "Cached protocol points at a stale system "
            f"({', '.join(stale_keys)} mismatch). Run "
            "`uv run --locked python prepare.py --force "
            "--experiment <name>` (or `--config <path>`) before training on this experiment branch."
        )


def validate_protocol_config(
    folds: tuple[prepare.FoldSpec, ...],
    general_config: dict[str, Any],
) -> None:
    """Check the cached protocol has folds, positive rollout/batch sizes, and validation seeds for every fold."""
    if not folds:
        raise RuntimeError("Cached protocol has no configured folds.")
    if int(general_config["validation_n_rollouts"]) <= 0:
        raise RuntimeError("Cached protocol validation_n_rollouts must be positive.")
    if int(general_config["validation_eval_batch_size"]) <= 0:
        raise RuntimeError("Cached protocol validation_eval_batch_size must be positive.")
    empty_seed_runs = [fold.name for fold in folds if not tuple(fold.validation_seeds)]
    if empty_seed_runs:
        raise RuntimeError(f"Cached protocol has folds without validation seeds: {empty_seed_runs}.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one qualitative candidate archive.")
    parser.add_argument(
        "--resume-run",
        default=None,
        help="Reuse completed fold results; incomplete training cannot resume without optimizer state.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to qualitative_config.yaml. Overrides --experiment.",
    )
    return parser.parse_args(argv)


def print_training_completion(
    *,
    run_id: str,
    run_dir: Path,
    summary: dict[str, Any],
    guardrail_status: str,
    timed_out_folds: list[str],
) -> None:
    print("")
    print("Train finished")
    print(f"Run ID                    : {run_id}")
    print(f"Candidate                 : {summary['candidate_description']}")
    print(f"Mean benchmark score      : {summary['validation_benchmark_score_mean']}")
    print(f"Mean time to goal         : {summary['validation_mean_time_to_goal_mean']}")
    print(f"Mean validation cost      : {summary['validation_mean_cost_mean']} (diagnostic)")
    print(f"Mean nonfinite rollouts   : {summary['validation_nonfinite_rollouts_mean']:.6f}")
    if timed_out_folds:
        print(f"Time-budget folds         : {', '.join(timed_out_folds)}")
    else:
        print("Time-budget folds         : none")
    print(f"Guardrail status          : {guardrail_status}")
    print(f"Run archive               : {run_dir}")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point: train one candidate across all fixed folds, archive the run, and apply guardrails."""
    # Resolve the candidate, active goals, and frozen protocol.
    args = parse_args(argv)
    config_path = resolve_cli_config_path(experiment=args.experiment, config=args.config)
    candidate = load_candidate_config(config_path)
    resume_run_id = None if args.resume_run is None else str(args.resume_run)
    qualitative_config = load_qualitative_config(config_path)
    goals = load_goals(campaign_path(qualitative_config, "goals_path"))
    goal_version = current_goal_version(goals)
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_id = resume_run_id if resume_run_id is not None else next_run_id(runs_dir)
    run_dir = runs_dir / run_id

    folds, general_config = load_or_prepare_config(config_path)
    # Per-attempt workspaces preserve interrupted/rejected controllers across later runs.
    for key in ("log_dir", "checkpoint_path", "eval_path", "generated_config_dir"):
        general_config[key] = str(Path(str(general_config[key])) / run_id)
    launch_environment = configure_training_environment()
    print(training_environment_log_line(launch_environment))
    general_config["launch_environment"] = launch_environment
    run_state: dict[str, Any]
    lifecycle: dict[str, Any]
    # Check lifecycle readiness before creating or resuming the run record.
    if resume_run_id is None:
        lifecycle = workflow.training_context(run_id=run_id, config_path=config_path)
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        if not (run_dir / "run.json").exists():
            raise FileNotFoundError(f"Cannot resume run without run.json: {run_dir}")
        run_state = read_run_state(run_dir / "run.json")
        validate_resume_run_state(
            run_dir=run_dir,
            run_id=run_id,
            run_state=run_state,
            qualitative_config=qualitative_config,
            candidate=candidate,
        )
        if run_id != "run_000":
            workflow.require_committed_candidate_files(config_path)
    validate_protocol_config(folds, general_config)
    validate_protocol_against_prepare(qualitative_config, general_config)
    run_json_path = run_dir / "run.json"
    if resume_run_id is None:
        run_state = create_initial_run_state(
            run_dir=run_dir,
            run_id=run_id,
            goal_version=goal_version,
            commit=current_commit(),
            general_config=general_config,
            candidate=candidate,
            launch_environment=launch_environment,
        )
        if lifecycle.get("proposal_text") is not None:
            proposal_path = run_dir / "proposal.md"
            proposal_path.write_text(str(lifecycle["proposal_text"]), encoding="utf-8")
            pending_path = Path(str(lifecycle["pending_proposal_path"]))
            pending_path.unlink()
            run_state["proposal_path"] = str(proposal_path)
            run_state["incumbent_run"] = str(lifecycle["incumbent_run"])
            write_run_state(run_dir / "run.json", run_state, allow_overwrite=True)
        run_state = append_run_status(
            run_json_path, run_state, "training", dedup=False, allow_overwrite=run_json_path.exists()
        )
    else:
        run_state = prepare_resume_run_state(
            run_dir=run_dir,
            run_state=run_state,
            general_config=general_config,
            launch_environment=launch_environment,
        )

    if resume_run_id is None:
        atomic_write_json(run_dir / "candidate.json", dict(candidate))
        atomic_write_json(run_dir / "protocol.json", general_config)

    checkpoint_root = Path(general_config["checkpoint_path"])
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    Path(general_config["eval_path"]).mkdir(parents=True, exist_ok=True)
    Path(general_config["log_dir"]).mkdir(parents=True, exist_ok=True)
    Path(general_config["generated_config_dir"]).mkdir(parents=True, exist_ok=True)

    # Synthesize each fixed seed fold and collect its validation evidence.
    pbc_train = load_pbc_train_module()
    fold_results = []
    for fold in tqdm(folds, desc="Folds", unit="run"):
        fold_results.append(
            train_one_fold(
                fold,
                general_config=general_config,
                pbc_train=pbc_train,
                candidate=candidate,
                resume=resume_run_id is not None,
            )
        )
    fold_results.sort(key=lambda item: str(item["validation_name"]))

    # Archive the result and check validity; acceptance remains a human decision.
    summary = summarize_folds(fold_results, general_config, candidate)
    summary["launch_environment"] = launch_environment
    atomic_write_json(checkpoint_root / SUMMARY_FILENAME, summary)
    archive_info = archive_candidate_run(
        run_dir=run_dir,
        summary=summary,
        qualitative_config=qualitative_config,
        general_config=general_config,
        candidate=candidate,
    )
    guardrail_result, guardrails_path = apply_guardrails_to_archive(
        run_dir=run_dir,
        qualitative_config=qualitative_config,
        prepare_config=general_config,
    )
    guardrail_status = str(guardrail_result["status"])
    final_status = "evaluated" if guardrail_status == "pass" else "invalid"
    run_state = append_run_status(
        run_json_path,
        run_state,
        final_status,
        {
            "validation_summary_path": str(run_dir / SUMMARY_FILENAME),
            "guardrail_status": guardrail_status,
            "guardrails_path": str(guardrails_path),
            "timed_out_folds": archive_info["timed_out_folds"],
            "validation_benchmark_score_mean": summary["validation_benchmark_score_mean"],
            "validation_mean_cost_mean": summary["validation_mean_cost_mean"],
        },
        dedup=False,
        allow_overwrite=run_json_path.exists(),
    )

    print_training_completion(
        run_id=run_id,
        run_dir=run_dir,
        summary=summary,
        guardrail_status=guardrail_status,
        timed_out_folds=archive_info["timed_out_folds"],
    )
    summary["run_id"] = run_id
    summary["run_dir"] = str(run_dir)
    summary["run_status"] = run_state["status"]
    summary["guardrail_status"] = guardrail_status
    return summary


if __name__ == "__main__":
    main()
