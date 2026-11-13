"""Define the frozen experiment protocol and prepare its working directories and cache."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from campaign.utils import (
    REPO_ROOT,
    load_minimal_yaml,
    read_json as load_json,
    require_explicit_config_path,
)
from campaign.utils.paths import campaign_working_dir
from campaign.preparation import (
    _prepare_directory,
    load_config,
    reset_qualitative_campaign_state,
    save_config,
)

DEFAULT_VALIDATION_SCORE_WEIGHTS: dict[str, float] = {
    "nonfinite_rollouts": 1000000.0,
    "mean_collisions": 100000.0,
    "mean_obstacle_violations": 1000.0,
    "mean_box_obstacle_violations": 1000.0,
    "negative_min_obstacle_margin": 100.0,
    "negative_min_box_obstacle_margin": 100.0,
    "mean_time_to_goal": 1.0,
    "mean_final_goal_distance": 10.0,
    "max_final_goal_distance": 5.0,
}


@dataclass(frozen=True)
class FoldSpec:
    """Fixed training seed and validation seeds defining one protocol fold."""

    name: str
    train_seed: int
    validation_seeds: tuple[int, ...]

    @classmethod
    def from_config(cls, payload: dict[str, Any]) -> "FoldSpec":
        """Build a FoldSpec from a protocol fold mapping."""
        return cls(
            name=str(payload["name"]),
            train_seed=int(payload["train_seed"]),
            validation_seeds=tuple(int(seed) for seed in payload["validation_seeds"]),
        )


def _load_experiment_config(config_path: str | Path | None) -> tuple[Path, dict[str, Any]]:
    resolved = require_explicit_config_path(config_path)
    return resolved, load_minimal_yaml(resolved)


def _configured_folds(protocol: dict[str, Any], resolved_path: Path) -> tuple[FoldSpec, ...]:
    """Build fixed folds from the already-loaded protocol."""
    if not isinstance(protocol, dict) or "expected_folds" not in protocol:
        raise ValueError(f"{resolved_path} must declare protocol.expected_folds.")
    expected_folds = protocol["expected_folds"]
    if not expected_folds:
        raise ValueError("protocol.expected_folds must contain at least one fold.")
    required_fold_count = int(protocol.get("required_fold_count", len(expected_folds)))
    if required_fold_count != len(expected_folds):
        raise ValueError("required_fold_count must match the number of expected_folds.")
    return tuple(FoldSpec.from_config(fold) for fold in expected_folds)


def _system_binding(qualitative_config: dict[str, Any]) -> tuple[str, str, Path, Path]:
    """Read the active experiment's system binding."""
    campaign = qualitative_config["campaign"]
    return (
        str(campaign["benchmark_name"]),
        str(campaign["system_name"]),
        REPO_ROOT / str(campaign["xml_path"]),
        REPO_ROOT / str(campaign["base_system_config_path"]),
    )


def _default_validation_score_weights(base_system_config_path: Path) -> dict[str, float]:
    weights = dict(DEFAULT_VALIDATION_SCORE_WEIGHTS)
    try:
        base_system_config = load_json(base_system_config_path)
    except (FileNotFoundError, ValueError, OSError):
        return weights

    has_box_obstacles = bool(base_system_config.get("box_obstacles"))
    metric_types = {
        str(metric.get("type", ""))
        for metric in base_system_config.get("task", {}).get("metrics", ())
        if isinstance(metric, dict)
    }
    has_box_metrics = bool(metric_types & {"box_obstacle_violations", "min_box_obstacle_margin"})
    if not (has_box_obstacles or has_box_metrics):
        weights.pop("mean_box_obstacle_violations", None)
        weights.pop("negative_min_box_obstacle_margin", None)
    return weights


def _validation_score_weights(
    protocol: dict[str, Any],
    *,
    base_system_config_path: Path,
) -> dict[str, float]:
    configured = protocol.get("validation_score_weights", None)
    if configured is None:
        return _default_validation_score_weights(base_system_config_path)
    if not isinstance(configured, dict) or not configured:
        raise ValueError("protocol.validation_score_weights must be a non-empty mapping when set.")
    return {str(key): float(value) for key, value in configured.items()}


def build_config_pars_general(config_path: str | Path | None = None) -> dict[str, Any]:
    """Build the resolved general protocol config (paths, seeds, rollout counts, budgets, immutable keys) for an experiment."""
    resolved_config_path, qualitative_config = _load_experiment_config(config_path)
    working_dir = campaign_working_dir(qualitative_config, script_dir=resolved_config_path.parent)
    benchmark_name, system_name, xml_path, base_system_config_path = _system_binding(qualitative_config)
    protocol = qualitative_config["protocol"]
    folds = _configured_folds(protocol, resolved_config_path)
    return {
        "benchmark_name": benchmark_name,
        "system_name": system_name,
        "xml_path": str(xml_path),
        "base_system_config_path": str(base_system_config_path),
        "seed": int(protocol.get("seed", 42)),
        "num_seed_runs": len(folds),
        "num_folds": len(folds),
        "folds": [asdict(fold) for fold in folds],
        "test_seeds": [int(seed) for seed in protocol.get("test_seeds", [901])],
        "validation_metric": str(protocol.get("validation_metric", "benchmark_score")),
        "validation_period": int(protocol.get("validation_period", 100)),
        "validation_score_weights": _validation_score_weights(
            protocol,
            base_system_config_path=base_system_config_path,
        ),
        "time_to_goal_radius": float(protocol.get("time_to_goal_radius", 0.12)),
        "time_to_goal_failure_value": str(protocol.get("time_to_goal_failure_value", "t_end")),
        "base_path": str(working_dir / "cached_data"),
        "checkpoint_path": str(working_dir / "checkpoints"),
        "eval_path": str(working_dir / "eval"),
        "log_dir": str(working_dir / "logs"),
        "generated_config_dir": str(working_dir / "generated_configs"),
        "n_train": int(protocol.get("n_train", 512)),
        "n_valid": int(protocol.get("n_valid", 256)),
        "validation_n_rollouts": int(protocol.get("validation_n_rollouts_per_seed", 96)),
        "validation_eval_batch_size": int(protocol.get("validation_eval_batch_size", 12)),
        "inference_timing_repeats": int(protocol.get("inference_timing_repeats", 10)),
        "test_n_rollouts": int(protocol.get("test_n_rollouts", 192)),
        "test_eval_batch_size": int(protocol.get("test_eval_batch_size", 6)),
        "evaluation_platform": str(protocol.get("evaluation_platform", "cpu")),
        "fold_time_budget_seconds": float(protocol.get("fold_time_budget_seconds", 7200.0)),
        "resample_train_batch": bool(protocol.get("resample_train_batch", False)),
        "control_squash": bool(protocol.get("control_squash", True)),
        "immutable_protocol_keys": [
            "x0",
            "xbar",
            "std_ini",
            "init_noise_mask_per_entity",
            "qvel_disturbance",
            "bounds",
            "obstacles",
            "box_obstacles",
            "agent_radius",
            "collision_security_margin",
            "min_dist",
            "t_end",
            "n_agents",
            "qpos_idx",
            "qvel_idx",
            "position_indices",
            "quaternion_indices_per_entity",
            "control_interface.type",
            "control_interface.params.arm_length",
            "control_interface.params.yaw_reaction_coeff",
            "control_interface.params.rotor_min",
            "control_interface.params.rotor_max",
            "pre_stab_mode",
        ],
    }


def load_folds_and_config(
    base_path: str | Path,
) -> tuple[tuple[FoldSpec, ...], dict[str, Any]]:
    config = load_config(base_path)
    return tuple(FoldSpec.from_config(fold) for fold in config["folds"]), config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the PBC Crazyflie validation protocol.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Start a new campaign: delete all runs, incumbents, feedback and working artifacts, reset results.tsv, search_journal.md and goals.yaml, and rebuild the cached protocol.",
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
    return parser.parse_args()


def main(*, force: bool = False, config_path: str | Path | None = None) -> None:
    """CLI entry point: prepare cached protocol/data and campaign working directories for one experiment."""
    config = build_config_pars_general(config_path)

    for key in ("checkpoint_path", "eval_path", "log_dir", "generated_config_dir"):
        _prepare_directory(Path(config[key]), force=force)

    base_path = Path(config["base_path"])
    _prepare_directory(base_path, force=force)
    reset_qualitative_campaign_state(force=force, config_path=config_path)

    xml_path = Path(config["xml_path"])
    base_system_config_path = Path(config["base_system_config_path"])
    if not xml_path.exists():
        raise FileNotFoundError(f"Missing MJCF XML: {xml_path}")
    if not base_system_config_path.exists():
        raise FileNotFoundError(f"Missing system config: {base_system_config_path}")

    save_config(config)

    print(f"Prepared {config['benchmark_name']}")
    print(f"Cached protocol in {base_path}")


if __name__ == "__main__":
    from campaign.utils import resolve_cli_config_path

    _args = parse_args()
    _config_path = resolve_cli_config_path(experiment=_args.experiment, config=_args.config)
    main(force=_args.force, config_path=_config_path)
