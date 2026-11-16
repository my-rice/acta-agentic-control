from __future__ import annotations

from pathlib import Path
from typing import Any

from campaign.utils.paths import CONFIG_SOURCE_DIR_KEY, campaign_path
from campaign.utils.yaml import load_minimal_yaml


# ---------------------------------------------------------------------------
# Config loading and path helpers
# ---------------------------------------------------------------------------

def load_qualitative_config(path: str | Path) -> dict[str, Any]:
    """Load and validate an experiment's qualitative_config.yaml, recording its source directory."""
    config = load_minimal_yaml(path)
    validate_qualitative_config(config)
    config[CONFIG_SOURCE_DIR_KEY] = str(Path(path).resolve().parent)
    return config


def require_explicit_config_path(path: str | Path | None) -> Path:
    """Resolve an explicit config, or use the packaged medium configuration."""
    if path is None:
        from campaign.utils.paths import DEFAULT_CONFIG_PATH
        return DEFAULT_CONFIG_PATH
    return Path(path).resolve()


def resolve_cli_config_path(*, experiment: str | None, config: str | Path | None) -> Path:
    """Resolve an explicit config or the single packaged experiment."""
    if config is not None:
        return require_explicit_config_path(config)
    if experiment not in (None, "crazyflies4_medium"):
        raise SystemExit("The packaged experiment is crazyflies4_medium; use --config for a custom campaign location.")
    return require_explicit_config_path(None)


def load_goals(path: str | Path) -> dict[str, Any]:
    """Load and validate a goals.yaml document."""
    goals = load_minimal_yaml(path)
    validate_goal_document(goals)
    return goals


def current_goal_version(goals: dict[str, Any]) -> int:
    """Return the integer goal_version of a validated goals document."""
    validate_goal_document(goals)
    return int(goals["goal_version"])


def load_campaign_context(
    config_path: str | Path | None,
    *,
    path_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load qualitative config and resolve requested configured campaign paths."""
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    context: dict[str, Any] = {
        "config_path": str(resolved_config_path),
        "qualitative_config": qualitative_config,
    }
    for key in path_keys:
        context[key] = campaign_path(qualitative_config, key)
    return context


# ---------------------------------------------------------------------------
# Config shape helpers
# ---------------------------------------------------------------------------

def require_mapping(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping.")
    return value


def require_list(payload: dict[str, Any], key: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list.")
    return value


def validate_goal_document(goals: dict[str, Any]) -> None:
    """Check that a goals.yaml document has the required top-level keys and well-formed preferences."""
    for key in ("goal_version", "campaign", "fixed_task_reference", "current_search_focus"):
        if key not in goals:
            raise ValueError(f"goals.yaml is missing {key!r}.")
    if int(goals["goal_version"]) < 1:
        raise ValueError("goal_version must be positive.")
    preferences = require_list(goals, "preferences")
    if not preferences:
        raise ValueError("preferences must not be empty.")
    for preference in preferences:
        if not isinstance(preference, dict):
            raise ValueError("Each preference must be a mapping.")
        for key in ("id", "description", "priority", "scope", "status", "introduced_by"):
            if key not in preference:
                raise ValueError(f"Preference is missing {key!r}.")


def validate_qualitative_config(config: dict[str, Any]) -> None:
    """Check that a qualitative_config.yaml has the required sections and valid protocol/guardrail invariants."""
    keys = ('campaign', 'paths', 'protocol', 'guardrails', 'evidence', 'plots', 'videos', 'human_feedback')

    for key in keys:
        require_mapping(config, key)

    for key in ("working_dir", "pending_proposal_path", "goal_snapshots_dir"):
        value = config["paths"].get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"paths.{key} must be a non-empty path string.")

    protocol = config["protocol"]
    expected_folds = require_list(protocol, "expected_folds")
    if not expected_folds:
        raise ValueError("protocol.expected_folds must contain at least one fold.")
    if int(protocol.get("required_fold_count", -1)) != len(expected_folds):
        raise ValueError("required_fold_count must match the number of expected_folds.")
    if int(protocol.get("validation_n_rollouts_per_seed", 0)) <= 0:
        raise ValueError("validation_n_rollouts_per_seed must be positive.")
    if int(protocol.get("validation_eval_batch_size", 0)) <= 0:
        raise ValueError("validation_eval_batch_size must be positive.")
    if int(protocol.get("inference_timing_repeats", 10)) <= 0:
        raise ValueError("inference_timing_repeats must be positive.")

    # The following protocol fields are optional (prepare.py falls back to its own
    # frozen defaults when unset).
    for positive_int_key in ("seed", "validation_period", "n_train", "n_valid", "test_n_rollouts", "test_eval_batch_size"):
        if positive_int_key in protocol and int(protocol[positive_int_key]) <= 0:
            raise ValueError(f"protocol.{positive_int_key} must be positive when set.")
    if "test_seeds" in protocol and not require_list(protocol, "test_seeds"):
        raise ValueError("protocol.test_seeds must not be empty when set.")
    if "time_to_goal_radius" in protocol and float(protocol["time_to_goal_radius"]) <= 0:
        raise ValueError("protocol.time_to_goal_radius must be positive when set.")
    if "validation_metric" in protocol and not str(protocol["validation_metric"]):
        raise ValueError("protocol.validation_metric must not be empty when set.")
    if "time_to_goal_failure_value" in protocol and not str(protocol["time_to_goal_failure_value"]):
        raise ValueError("protocol.time_to_goal_failure_value must not be empty when set.")
    if "evaluation_platform" in protocol and str(protocol["evaluation_platform"]) not in ("cpu", "cuda"):
        raise ValueError("protocol.evaluation_platform must be 'cpu' or 'cuda' when set.")
    for bool_key in ("resample_train_batch", "control_squash"):
        if bool_key in protocol and not isinstance(protocol[bool_key], bool):
            raise ValueError(f"protocol.{bool_key} must be a boolean when set.")

    allowed_statuses = set(require_list(config["guardrails"], "allowed_statuses"))
    if allowed_statuses != {"pass", "invalid"}:
        raise ValueError("guardrails.allowed_statuses must be exactly ['pass', 'invalid'].")


# ---------------------------------------------------------------------------
# Protocol validation helpers
# ---------------------------------------------------------------------------

def validate_protocol_against_prepare(
    config: dict[str, Any],
    prepare_config: dict[str, Any],
) -> None:
    """Check that the qualitative protocol (folds, seeds, rollout counts) matches the cached prepare.py config."""
    validate_qualitative_config(config)
    protocol = config["protocol"]
    expected_folds = protocol["expected_folds"]
    source_folds = prepare_config["folds"]
    if len(expected_folds) != int(prepare_config["num_folds"]):
        raise ValueError("Qualitative fold count does not match prepare.py.")
    if len(expected_folds) != len(source_folds):
        raise ValueError("Qualitative expected_folds length does not match prepare.py.")

    for expected, source in zip(expected_folds, source_folds, strict=True):
        if str(expected["name"]) != str(source["name"]):
            raise ValueError("Qualitative fold names do not match prepare.py.")
        if int(expected["train_seed"]) != int(source["train_seed"]):
            raise ValueError("Qualitative train seeds do not match prepare.py.")
        expected_validation = [int(seed) for seed in expected["validation_seeds"]]
        source_validation = [int(seed) for seed in source["validation_seeds"]]
        if expected_validation != source_validation:
            raise ValueError("Qualitative validation seeds do not match prepare.py.")

    for key in ("validation_period", "fold_time_budget_seconds", "n_train", "n_valid",
                "test_seeds", "test_n_rollouts", "test_eval_batch_size", "evaluation_platform",
                "resample_train_batch", "control_squash", "time_to_goal_radius"):
        if key in protocol and protocol[key] != prepare_config.get(key):
            raise ValueError(f"Cached protocol differs from the frozen campaign: {key}.")

    if int(protocol["validation_n_rollouts_per_seed"]) != int(prepare_config["validation_n_rollouts"]):
        raise ValueError("Qualitative validation rollout count does not match prepare.py.")
    if int(protocol["validation_eval_batch_size"]) != int(prepare_config["validation_eval_batch_size"]):
        raise ValueError("Qualitative validation batch size does not match prepare.py.")
