from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from campaign.utils.artifacts import read_json, atomic_write_json
from campaign.utils.run_state import parse_run_id

EVIDENCE_CATEGORY_RE = re.compile(r"^[A-Za-z0-9_]+$")


# ---------------------------------------------------------------------------
# Trajectory metric helpers
# ---------------------------------------------------------------------------

def trajectory_time_to_goal(
    *,
    trajectories_path: Path,
    system_config_path: Path,
    radius: float,
    failure_value: float | None = None,
) -> dict[str, Any]:
    """Compute per-rollout time-to-goal (steps until every agent first simultaneously enters radius; not settling) plus finite mean/max."""
    trajectories = np.asarray(np.load(trajectories_path), dtype=np.float64)
    if trajectories.ndim != 3:
        raise ValueError(f"Expected trajectories with shape (rollouts, time, state), got {trajectories.shape}")

    system_config = read_json(system_config_path)
    n_agents = int(system_config["n_agents"])
    xbar = np.asarray(system_config["xbar"], dtype=np.float64)
    position_indices = [int(index) for index in system_config["position_indices"]]
    entity_state_dim = xbar.size // n_agents
    if entity_state_dim * n_agents != xbar.size:
        raise ValueError("xbar length is not divisible by n_agents.")

    target_positions = np.stack(
        [
            xbar[agent_idx * entity_state_dim + np.asarray(position_indices)]
            for agent_idx in range(n_agents)
        ],
        axis=0,
    )
    final_failure_value = float(trajectories.shape[1] if failure_value is None else failure_value)

    times: list[float] = []
    for rollout in trajectories:
        positions = np.stack(
            [
                rollout[:, agent_idx * entity_state_dim + np.asarray(position_indices)]
                for agent_idx in range(n_agents)
            ],
            axis=1,
        )
        distances = np.linalg.norm(positions - target_positions[None, :, :], axis=-1)
        reached = np.all(distances <= float(radius), axis=1)
        if np.any(reached):
            times.append(float(np.argmax(reached)))
        else:
            times.append(final_failure_value)

    finite_times = [value for value in times if np.isfinite(value)]
    return {
        "time_to_goal_radius": float(radius),
        "time_to_goal_failure_value": final_failure_value,
        "mean_time_to_goal": float(np.mean(finite_times)) if finite_times else None,
        "max_time_to_goal": float(np.max(finite_times)) if finite_times else None,
        "time_to_goal_values": times,
    }


def add_time_to_goal_metrics(
    summary: dict[str, Any],
    *,
    output_dir: Path,
    system_config_path: Path,
    general_config: dict[str, Any],
) -> dict[str, Any]:
    """Augment an eval summary with time-to-goal metrics from saved trajectories and rewrite it to disk."""
    trajectories_path = output_dir / "trajectories.npy"
    failure_setting = general_config.get("time_to_goal_failure_value", "t_end")
    system_config = read_json(system_config_path)
    failure_value = None
    if failure_setting == "t_end":
        failure_value = float(system_config["t_end"])
    elif failure_setting is not None:
        failure_value = float(failure_setting)

    summary.update(
        trajectory_time_to_goal(
            trajectories_path=trajectories_path,
            system_config_path=system_config_path,
            radius=float(general_config["time_to_goal_radius"]),
            failure_value=failure_value,
        )
    )
    atomic_write_json(output_dir / "eval_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Scalar metric and ID helpers
# ---------------------------------------------------------------------------

def metric_value(summary: dict[str, Any], key: str, default: float = 1.0e30) -> float:
    """Return a finite float metric from a summary, substituting default for missing or non-finite values."""
    value = summary.get(key)
    if value is None:
        return float(default)
    value = float(value)
    if not np.isfinite(value):
        return float(default)
    return value


def evidence_id(run_id: str, fold_name: str, rollout_index: int, category: str) -> str:
    """Build a stable evidence identifier from run id, fold, rollout index, and category."""
    parse_run_id(run_id)
    if int(rollout_index) < 0:
        raise ValueError("rollout_index must be non-negative.")
    if EVIDENCE_CATEGORY_RE.fullmatch(category) is None:
        raise ValueError(f"Invalid evidence category {category!r}.")
    match = re.search(r"(\d+)$", fold_name)
    if match is None:
        raise ValueError(f"Cannot derive evidence fold label from {fold_name!r}.")
    return f"ev_{run_id}_f{int(match.group(1))}_r{int(rollout_index):02d}_{category}"
