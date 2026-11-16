"""Map a validated candidate into the fixed controller and backend training settings."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from campaign.candidate_schema import CONTROL_INTERFACE_FIELDS, validate_candidate_config
from campaign.utils import load_minimal_yaml

CANDIDATE_CONFIG_FILENAME = "candidate_config.yaml"


def candidate_config_path(config_path: str | Path) -> Path:
    """Return the sibling candidate_config.yaml path for this task's qualitative_config.yaml."""
    return Path(config_path).resolve().parent / CANDIDATE_CONFIG_FILENAME


def load_candidate_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate this task's tunable candidate_config.yaml."""
    path = candidate_config_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing candidate config: {path}")
    candidate = load_minimal_yaml(path)
    validate_candidate_config(candidate)
    return candidate


def apply_candidate_to_system_config(
    base_system_config: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Return a copy of the base system config with the validated candidate's controller, prestabilizer, cost, and input settings applied."""
    candidate = copy.deepcopy(candidate)
    validate_candidate_config(candidate)

    system_config = copy.deepcopy(base_system_config)
    system_config["learning_rate"] = float(candidate["learning_rate"])
    system_config["epochs"] = int(candidate["epochs"])
    system_config["n_xi"] = int(candidate["n_xi"])
    system_config["l"] = int(candidate["l"])
    system_config["std_ini_param"] = float(candidate["std_ini_param"])
    system_config["output_amplification"] = float(candidate["output_amplification"])
    system_config["psi_u_inner_output_gain"] = float(candidate["psi_u_inner_output_gain"])
    system_config["pre_stab_K"] = float(candidate["pre_stab_K"])
    system_config["q_diag_per_entity"] = [float(v) for v in candidate["q_diag_per_entity"]]

    interface_params = system_config["control_interface"]["params"]
    for key in CONTROL_INTERFACE_FIELDS:
        interface_params[key] = float(candidate[key])

    loss_weights = candidate["loss_weights"]
    for term in system_config["task"]["cost_terms"]:
        key = f"{term['type']}_{term.get('where', 'running')}"
        if key in loss_weights:
            term["weight"] = float(loss_weights[key])

    input_scales = candidate["controller_input_scales"]
    input_clips = candidate["controller_input_clips"]
    for block in system_config["task"]["controller_inputs"]:
        block_type = str(block["type"])
        if block_type in input_scales:
            block["scale"] = float(input_scales[block_type])
        if block_type in input_clips:
            clip = input_clips[block_type]
            block["clip"] = None if clip is None else float(clip)

    return system_config


def materialize_system_config(
    output_path: str | Path,
    *,
    base_system_config_path: str | Path,
    candidate: dict[str, Any],
) -> Path:
    """Write a generated system config to output_path by applying a candidate to the base system config."""
    with Path(base_system_config_path).open("r", encoding="utf-8") as handle:
        base_system_config = json.load(handle)
    system_config = apply_candidate_to_system_config(base_system_config, candidate)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(system_config, indent=2), encoding="utf-8")
    return output_path


def train_config_kwargs(
    *,
    candidate: dict[str, Any],
    general_config: dict[str, Any],
    fold: Any,
    system_config_path: str | Path,
    save_path: str | Path,
) -> dict[str, Any]:
    """Assemble the keyword arguments for one src/train.py fold run from the candidate, protocol config, and fold."""
    validate_candidate_config(candidate)
    return {
        "xml_path": str(general_config["xml_path"]),
        "system_config_path": str(system_config_path),
        "seed": int(fold.train_seed),
        "n_train": int(general_config["n_train"]),
        "n_valid": int(general_config["n_valid"]),
        "validation_period": int(general_config["validation_period"]),
        "save_path": str(save_path),
        "epochs": int(candidate["epochs"]),
        "learning_rate": float(candidate["learning_rate"]),
        "n_xi_override": int(candidate["n_xi"]),
        "l_override": int(candidate["l"]),
        "batch_size": int(candidate["batch_size"]),
        "grad_accum_steps": int(candidate["grad_accum_steps"]),
        "std_ini_param": float(candidate["std_ini_param"]),
        "pre_stab_K": float(candidate["pre_stab_K"]),
        "objective": str(candidate["objective"]),
        "cvar_alpha": float(candidate["cvar_alpha"]),
        "softmax_beta": float(candidate["softmax_beta"]),
        "output_amplification": float(candidate["output_amplification"]),
        "psi_u_inner_output_gain": float(candidate["psi_u_inner_output_gain"]),
        "controller_input_clip": float(candidate["controller_input_clip"]),
        "control_squash": bool(general_config["control_squash"]),
        "control_margin": float(candidate["control_margin"]),
        "alpha_terminal": float(candidate["alpha_terminal"]),
        "grad_clip_norm": float(candidate["grad_clip_norm"]),
        "resample_train_batch": bool(general_config["resample_train_batch"]),
        "max_wall_time_seconds": float(general_config["fold_time_budget_seconds"]),
        "early_stopping_epsilon": candidate["early_stopping_epsilon"],
        "early_stopping_patience": int(candidate["early_stopping_patience"]),
    }


def candidate_description(candidate: dict[str, Any]) -> str:
    """Return a short human-readable summary of a candidate's key objective and controller settings."""
    validate_candidate_config(candidate)
    loss_weights = candidate["loss_weights"]
    return (
        f"{candidate['objective']} objective, "
        f"REN n_xi={int(candidate['n_xi'])}, l={int(candidate['l'])}, "
        f"lr={float(candidate['learning_rate']):.3g}, "
        f"margin={float(candidate['control_margin']):.3g}, "
        f"state_l2_terminal={float(loss_weights['state_l2_terminal']):.3g}, "
        f"alpha_terminal={float(candidate['alpha_terminal']):.3g}"
    )
