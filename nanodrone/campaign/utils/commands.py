from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from campaign.utils.artifacts import append_log_line, read_json
from campaign.utils.metrics import add_time_to_goal_metrics
from campaign.utils.paths import REPO_ROOT


# ---------------------------------------------------------------------------
# Evaluation command helpers
# ---------------------------------------------------------------------------

def run_evaluate_command(
    *,
    checkpoint_path: Path,
    system_config_path: Path,
    output_dir: Path,
    seed: int,
    n_rollouts: int,
    eval_batch_size: int,
    general_config: dict[str, Any],
    log_path: Path,
) -> dict[str, Any]:
    """Run src/evaluate.py for one checkpoint and seed, returning the eval summary with time-to-goal metrics added."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m", "src.evaluate",
        "--xml_path",
        str(general_config["xml_path"]),
        "--checkpoint_path",
        str(checkpoint_path),
        "--n_rollouts",
        str(int(n_rollouts)),
        "--eval_batch_size",
        str(int(eval_batch_size)),
        "--seed",
        str(int(seed)),
        "--output_dir",
        str(output_dir),
    ]
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.70")
    evaluation_platform = general_config.get("evaluation_platform")
    if evaluation_platform:
        env["JAX_PLATFORMS"] = str(evaluation_platform)

    append_log_line(log_path, "")
    append_log_line(log_path, "evaluate command: " + " ".join(command))
    with log_path.open("a", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=log_file,
            check=True,
        )

    summary = read_json(output_dir / "eval_summary.json")
    return add_time_to_goal_metrics(
        summary,
        output_dir=output_dir,
        system_config_path=system_config_path,
        general_config=general_config,
    )


# ---------------------------------------------------------------------------
# Timing command helpers
# ---------------------------------------------------------------------------

def run_timing_command(
    *,
    checkpoint_path: Path,
    output_dir: Path,
    seed: int,
    n_rollouts: int,
    eval_batch_size: int,
    timing_repeats: int,
    general_config: dict[str, Any],
    log_path: Path,
) -> dict[str, Any]:
    """Run src/evaluate.py in timing-only mode for one checkpoint and seed, returning the timing summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m", "src.evaluate",
        "--xml_path",
        str(general_config["xml_path"]),
        "--checkpoint_path",
        str(checkpoint_path),
        "--n_rollouts",
        str(int(n_rollouts)),
        "--eval_batch_size",
        str(int(eval_batch_size)),
        "--seed",
        str(int(seed)),
        "--output_dir",
        str(output_dir),
        "--timing_only",
        "--timing_repeats",
        str(int(timing_repeats)),
    ]
    env = os.environ.copy()
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.70")
    evaluation_platform = general_config.get("evaluation_platform")
    if evaluation_platform:
        env["JAX_PLATFORMS"] = str(evaluation_platform)

    append_log_line(log_path, "")
    append_log_line(log_path, "timing command: " + " ".join(command))
    with log_path.open("a", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=log_file,
            check=True,
        )

    return read_json(output_dir / "timing_summary.json")
