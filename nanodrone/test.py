"""Evaluate a selected archived controller on the fixed held-out test seeds."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import prepare
from campaign.utils import (
    load_qualitative_config,
    metric_value,
    resolve_cli_config_path,
    run_evaluate_command,
    atomic_write_json,
)
from campaign.test_targets import resolve_test_target



def summarize_test_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-evaluation held-out results into finite means and per-run value lists for each metric."""
    metrics = (
        "nonfinite_rollouts",
        "mean_cost",
        "mean_collisions",
        "mean_obstacle_violations",
        "mean_box_obstacle_violations",
        "mean_time_to_goal",
        "mean_final_goal_distance",
        "min_obstacle_margin",
        "min_box_obstacle_margin",
    )
    summary: dict[str, Any] = {
        "metric": "mean_cost",
        "num_evaluations": len(results),
        "evaluations": results,
    }
    for metric in metrics:
        values = [metric_value(result["eval_summary"], metric, default=np.nan) for result in results]
        finite = [value for value in values if np.isfinite(value)]
        summary[f"{metric}_mean"] = float(np.mean(finite)) if finite else None
        summary[f"{metric}_values"] = [float(value) if np.isfinite(value) else None for value in values]
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PBC Crazyflie checkpoints on fixed held-out seeds.")
    parser.add_argument(
        "--target",
        choices=("incumbent", "best_by_benchmark", "specific_run"),
        default="incumbent",
        help="Which archived qualitative run set to evaluate on held-out test seeds.",
    )
    parser.add_argument("--run-id", default=None, help="Archived run ID for --target specific_run, e.g. run_001.")
    parser.add_argument(
        "--goal-version",
        type=int,
        default=None,
        help="Goal version for incumbent or best_by_benchmark lookup. Defaults to current incumbent.",
    )
    parser.add_argument(
        "--experiment",
        default=None,
        help="Experiment name: crazyflies4_medium. Uses config/qualitative_config.yaml.",
    )
    parser.add_argument("--config", default=None, help="Path to qualitative_config.yaml. Overrides --experiment.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point: evaluate a resolved target's checkpoints on the fixed held-out test seeds and write summaries."""
    args = parse_args(argv)
    args.config = str(resolve_cli_config_path(experiment=args.experiment, config=args.config))

    qualitative_config = load_qualitative_config(args.config)
    test_target = resolve_test_target(
        target=str(args.target),
        qualitative_config=qualitative_config,
        goal_version=args.goal_version,
        run_id=args.run_id,
    )
    base_path = prepare.build_config_pars_general(args.config)["base_path"]
    _, general_config = prepare.load_folds_and_config(base_path)
    if int(general_config["test_n_rollouts"]) < 192:
        raise RuntimeError(
            "Cached protocol uses too few test rollouts. "
            "Run `python prepare.py --force --experiment <name>` "
            "(or `--config <path>`) when starting a new experiment branch."
        )

    output_root = Path(general_config["eval_path"]) / "test" / test_target.output_name
    log_root = Path(general_config["log_dir"])
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Held-out output already exists; preserve it before resolving recovery: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for fold in test_target.folds:
        for seed in general_config["test_seeds"]:
            eval_dir = output_root / fold.fold / f"seed_{int(seed)}"
            log_path = log_root / f"test_{test_target.output_name}_{fold.fold}_seed_{int(seed)}.log"
            eval_summary = run_evaluate_command(
                checkpoint_path=fold.checkpoint_path,
                system_config_path=fold.system_config_path,
                output_dir=eval_dir,
                seed=int(seed),
                n_rollouts=int(general_config["test_n_rollouts"]),
                eval_batch_size=int(general_config["test_eval_batch_size"]),
                general_config=general_config,
                log_path=log_path,
            )
            results.append(
                {
                    "fold": fold.fold,
                    "test_seed": int(seed),
                    "checkpoint_path": str(fold.checkpoint_path),
                    "system_config_path": str(fold.system_config_path),
                    "eval_dir": str(eval_dir),
                    "eval_summary": eval_summary,
                }
            )

    from src.paper_metrics import pool_evaluations
    # Each fold is a separate controller: one fold keeps the single file, several folds get one file each.
    paper_summaries = {}
    for fold in test_target.folds:
        paper = pool_evaluations([result["eval_dir"] for result in results if result["fold"] == fold.fold])
        target_dir = output_root if len(test_target.folds) == 1 else output_root / fold.fold
        atomic_write_json(target_dir / "paper_metrics.json", paper)
        paper_summaries[fold.fold] = paper["summary"]
    summary = summarize_test_results(results)
    summary["paper_metrics"] = paper["summary"] if len(test_target.folds) == 1 else paper_summaries
    summary["target"] = test_target.target
    summary["run_id"] = test_target.run_id
    summary["goal_version"] = test_target.goal_version
    summary["commit"] = test_target.commit
    summary["output_name"] = test_target.output_name
    summary["test_seeds"] = [int(seed) for seed in general_config["test_seeds"]]
    summary["n_rollouts_per_evaluation"] = int(general_config["test_n_rollouts"])
    summary["fold_checkpoints"] = [
        {
            "fold": fold.fold,
            "checkpoint_path": str(fold.checkpoint_path),
            "system_config_path": str(fold.system_config_path),
        }
        for fold in test_target.folds
    ]
    atomic_write_json(output_root / "test_summary.json", summary)

    print(f"Held-out test summary ({test_target.target})")
    print(f"Run ID               : {test_target.run_id}")
    print(f"Goal version         : {test_target.goal_version}")
    print(f"Evaluations          : {summary['num_evaluations']}")
    print(f"Mean test cost       : {summary['mean_cost_mean']}")
    print(f"Mean nonfinite       : {summary['nonfinite_rollouts_mean']}")
    print(f"Mean collisions      : {summary['mean_collisions_mean']}")
    print(f"Min obstacle margin  : {summary['min_obstacle_margin_mean']}")
    print(f"Min box margin       : {summary['min_box_obstacle_margin_mean']}")
    print(f"Mean time to goal    : {summary['mean_time_to_goal_mean']}")
    print(f"Mean final distance  : {summary['mean_final_goal_distance_mean']}")
    print(f"Saved metrics        : {output_root / 'test_summary.json'}")
    return summary


if __name__ == "__main__":
    main()
