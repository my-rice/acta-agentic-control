"""Execute one training fold, then evaluate its fixed validation seeds."""
from __future__ import annotations

import contextlib
import json
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from model import candidate_description, materialize_system_config, train_config_kwargs
from campaign.utils import append_log_line, local_timestamp, run_evaluate_command, atomic_write_json
from campaign.utils.paths import stored_path
from campaign.runtime import (
    FoldTimeoutError,
    TeeWriter,
    fold_time_limit,
    release_jax_caches,
    training_environment_log_line,
)
from campaign.validation import (
    aggregate_validation_results,
    finite_or_none,
    mean_finite_metric,
    validation_score,
)

if TYPE_CHECKING:
    import prepare


TRAINING_PROGRESS_FILENAME = "training_progress.json"
LEARNING_CURVES_FILENAME = "learning_curves.jsonl"


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def update_progress_for_timeout(
    *,
    progress_path: Path,
    checkpoint_path: Path,
    configured_budget_seconds: float,
    elapsed_training_seconds: float,
) -> None:
    progress = _read_optional_json(progress_path) or {}
    progress.update(
        {
            "elapsed_training_seconds": float(elapsed_training_seconds),
            "configured_fold_time_budget_seconds": float(configured_budget_seconds),
            "checkpoint_path": str(checkpoint_path),
            "updated_at": local_timestamp(),
            "status": "timeout",
        }
    )
    atomic_write_json(progress_path, progress)


def required_validation_artifacts_exist(eval_root: Path, validation_seeds: tuple[int, ...]) -> bool:
    """Return whether every validation seed directory contains the full set of expected eval artifacts."""
    required = (
        "eval_summary.json",
        "trajectories.npy",
        "controls.npy",
        "actuator_controls.npy",
        "costs.npy",
        "initial_states.npy",
        "disturbances.npy",
        "diagnostics.npz",
        "paper_metrics.json",
    )
    for validation_seed in validation_seeds:
        seed_dir = eval_root / f"seed_{int(validation_seed)}"
        if not seed_dir.is_dir():
            return False
        if any(not (seed_dir / filename).exists() for filename in required):
            return False
    return True


def existing_fold_result_is_complete(fold: prepare.FoldSpec, fold_dir: Path) -> dict[str, Any] | None:
    """Return a fold's cached result if its checkpoint, system config, and validation artifacts all exist, else None."""
    result_path = fold_dir / "fold_result.json"
    result = _read_optional_json(result_path)
    if result is None:
        return None
    for key in ("checkpoint_path", "checkpoint_meta_path", "system_config_path", "eval_dir"):
        if key in result:
            result[key] = str(stored_path(result[key]))
    checkpoint_path = Path(str(result.get("checkpoint_path", fold_dir / "controller.eqx")))
    system_config_path = Path(str(result.get("system_config_path", "")))
    eval_dir = Path(str(result.get("eval_dir", "")))
    if not checkpoint_path.exists() or not Path(str(checkpoint_path) + ".meta.json").exists():
        return None
    if not system_config_path.exists() or not eval_dir.is_dir():
        return None
    if not required_validation_artifacts_exist(eval_dir, tuple(fold.validation_seeds)):
        return None
    return result


def _remove_working_artifact(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def reset_fresh_fold_artifacts(
    *,
    checkpoint_path: Path,
    progress_path: Path,
    learning_curve_path: Path,
    fold_result_path: Path,
    fold_eval_dir: Path,
) -> None:
    """Delete any stale checkpoint, progress, curve, result, and eval artifacts before a fresh fold run."""
    for path in (
        checkpoint_path,
        Path(str(checkpoint_path) + ".meta.json"),
        progress_path,
        learning_curve_path,
        fold_result_path,
        fold_eval_dir,
    ):
        _remove_working_artifact(path)


def train_one_fold(
    fold: prepare.FoldSpec,
    *,
    general_config: dict[str, Any],
    pbc_train: ModuleType,
    candidate: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    """Train one checkpoint for a fold and validate it on all fold seeds within the time budget, returning the fold result.

    When resume is set, reuse an already-complete fold result; incomplete training is blocked.
    Otherwise stale fold artifacts are cleared for a fresh run.
    """
    checkpoint_root = Path(general_config["checkpoint_path"])
    eval_root = Path(general_config["eval_path"])
    generated_config_root = Path(general_config["generated_config_dir"])
    log_dir = Path(general_config["log_dir"])

    fold_dir = checkpoint_root / fold.name
    fold_eval_dir = eval_root / "validation" / fold.name
    fold_config_path = generated_config_root / fold.name / "system_config.json"
    checkpoint_path = fold_dir / "controller.eqx"
    progress_path = fold_dir / TRAINING_PROGRESS_FILENAME
    learning_curve_path = fold_dir / LEARNING_CURVES_FILENAME
    log_path = log_dir / f"{fold.name}_train.log"

    fold_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        existing_result = existing_fold_result_is_complete(fold, fold_dir)
        if existing_result is not None:
            append_log_line(log_path, f"RESUME_SKIP_COMPLETE: {fold.name}")
            return existing_result
        raise RuntimeError(
            "Incomplete fold cannot be resumed exactly: optimizer state is not archived. "
            "Preserve this attempt and resolve recovery with the human; do not warm-start it as a continuation."
        )
    else:
        reset_fresh_fold_artifacts(
            checkpoint_path=checkpoint_path,
            progress_path=progress_path,
            learning_curve_path=learning_curve_path,
            fold_result_path=fold_dir / "fold_result.json",
            fold_eval_dir=fold_eval_dir,
        )
    if log_path.exists():
        log_path.unlink()
    materialize_system_config(
        fold_config_path,
        base_system_config_path=general_config["base_system_config_path"],
        candidate=candidate,
    )

    append_log_line(log_path, fold.name)
    append_log_line(log_path, "candidate: " + candidate_description(candidate))
    append_log_line(log_path, f"train_seed={fold.train_seed} validation_seeds={list(fold.validation_seeds)}")
    launch_environment = general_config.get("launch_environment")
    if isinstance(launch_environment, dict):
        append_log_line(log_path, training_environment_log_line(launch_environment))

    configured_budget = float(general_config["fold_time_budget_seconds"])

    train_kwargs = train_config_kwargs(
        candidate=candidate,
        general_config=general_config,
        fold=fold,
        system_config_path=fold_config_path,
        save_path=checkpoint_path,
    )
    train_kwargs.update(
        {
            "progress_path": str(progress_path),
            "learning_curve_path": str(learning_curve_path),
            "progress_configured_fold_time_budget_seconds": float(configured_budget),
        }
    )
    train_config = pbc_train.TrainConfig(**train_kwargs)

    timed_out = False
    training_started_at = time.monotonic()
    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            stdout_tee = TeeWriter(sys.stdout, log_file)
            stderr_tee = TeeWriter(sys.stderr, log_file)
            with contextlib.redirect_stdout(stdout_tee), contextlib.redirect_stderr(stderr_tee):
                with fold_time_limit(configured_budget + 120.0):
                    _, best_validation_loss = pbc_train.train(train_config)
    except (FoldTimeoutError, TimeoutError) as exc:
        timed_out = True
        append_log_line(log_path, f"TIME_BUDGET_STOP: {exc}")
        update_progress_for_timeout(
            progress_path=progress_path,
            checkpoint_path=checkpoint_path,
            configured_budget_seconds=configured_budget,
            elapsed_training_seconds=time.monotonic() - training_started_at,
        )
        if not checkpoint_path.exists():
            raise RuntimeError(
                f"{fold.name} reached the fold time budget before producing a checkpoint."
            ) from exc
        print(f"Train time budget reached for {fold.name}; using existing checkpoint and continuing.")
        best_validation_loss = None

    release_jax_caches()
    validation_results = []
    for validation_seed in fold.validation_seeds:
        seed_eval_dir = fold_eval_dir / f"seed_{int(validation_seed)}"
        validation_summary = run_evaluate_command(
            checkpoint_path=checkpoint_path,
            system_config_path=fold_config_path,
            output_dir=seed_eval_dir,
            seed=int(validation_seed),
            n_rollouts=int(general_config["validation_n_rollouts"]),
            eval_batch_size=int(general_config["validation_eval_batch_size"]),
            general_config=general_config,
            log_path=log_path,
        )
        seed_score, seed_components = validation_score(validation_summary, general_config)
        validation_results.append(
            {
                "validation_seed": int(validation_seed),
                "eval_dir": str(seed_eval_dir),
                "validation_rank": [float(seed_score)],
                "validation_benchmark_score": float(seed_score),
                "validation_score_components": seed_components,
                "validation_summary": validation_summary,
            }
        )

    benchmark_score, score_components, rank = aggregate_validation_results(
        validation_results,
        general_config,
    )
    validation_summaries = [result["validation_summary"] for result in validation_results]

    result = {
        "validation_name": fold.name,
        "train_seed": int(fold.train_seed),
        "validation_seeds": [int(seed) for seed in fold.validation_seeds],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_meta_path": str(Path(str(checkpoint_path) + ".meta.json")),
        "system_config_path": str(fold_config_path),
        "eval_dir": str(fold_eval_dir),
        "best_training_validation_loss": finite_or_none(best_validation_loss),
        "timed_out": bool(timed_out),
        "validation_rank": rank,
        "validation_benchmark_score": float(benchmark_score),
        "validation_score_components": score_components,
        "validation_mean_cost": mean_finite_metric(validation_summaries, "mean_cost"),
        "validation_nonfinite_rollouts": mean_finite_metric(validation_summaries, "nonfinite_rollouts"),
        "validation_mean_collisions": mean_finite_metric(validation_summaries, "mean_collisions"),
        "validation_mean_obstacle_violations": mean_finite_metric(validation_summaries, "mean_obstacle_violations"),
        "validation_mean_box_obstacle_violations": mean_finite_metric(validation_summaries, "mean_box_obstacle_violations"),
        "validation_mean_time_to_goal": mean_finite_metric(validation_summaries, "mean_time_to_goal"),
        "validation_mean_final_goal_distance": mean_finite_metric(validation_summaries, "mean_final_goal_distance"),
        "validation_evaluations": validation_results,
        "validation_summary": {
            "num_validation_evaluations": len(validation_results),
            "validation_seeds": [int(seed) for seed in fold.validation_seeds],
            "mean_benchmark_score": float(benchmark_score),
            "mean_score_components": score_components,
            "mean_cost": mean_finite_metric(validation_summaries, "mean_cost"),
            "nonfinite_rollouts": mean_finite_metric(validation_summaries, "nonfinite_rollouts"),
            "mean_collisions": mean_finite_metric(validation_summaries, "mean_collisions"),
            "mean_obstacle_violations": mean_finite_metric(validation_summaries, "mean_obstacle_violations"),
            "mean_box_obstacle_violations": mean_finite_metric(validation_summaries, "mean_box_obstacle_violations"),
            "mean_time_to_goal": mean_finite_metric(validation_summaries, "mean_time_to_goal"),
            "mean_final_goal_distance": mean_finite_metric(validation_summaries, "mean_final_goal_distance"),
        },
    }
    atomic_write_json(fold_dir / "fold_result.json", result)
    return result
