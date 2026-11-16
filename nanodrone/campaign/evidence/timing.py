from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import platform
from importlib import metadata
from typing import Any

import numpy as np

from campaign.utils import read_json_object, run_timing_command, atomic_write_json

from campaign.evidence.constants import INFERENCE_TIMING_METRICS
from campaign.evidence.bundles import _robustness_summary
from campaign.evidence.plots import _configured_validation_pairs, _relative_plot


# ---------------------------------------------------------------------------
# Timing aggregation helpers
# ---------------------------------------------------------------------------

def _timing_repeat_values(summaries: list[dict[str, Any]]) -> dict[str, list[float]]:
    if not summaries:
        return {metric: [] for metric in INFERENCE_TIMING_METRICS}
    repeat_count = min(len(summary.get("sweep_seconds", [])) for summary in summaries)
    if repeat_count <= 0:
        return {metric: [] for metric in INFERENCE_TIMING_METRICS}

    values = {metric: [] for metric in INFERENCE_TIMING_METRICS}
    for repeat_index in range(repeat_count):
        sweep_seconds = float(sum(float(summary["sweep_seconds"][repeat_index]) for summary in summaries))
        n_rollouts = int(sum(int(summary["n_rollouts"]) for summary in summaries))
        rollout_steps = int(sum(int(summary["n_rollouts"]) * int(summary["t_end"]) for summary in summaries))
        values["validation_set_seconds"].append(sweep_seconds)
        values["seconds_per_rollout"].append(float(sweep_seconds / n_rollouts) if n_rollouts > 0 else np.nan)
        values["rollouts_per_second"].append(float(n_rollouts / sweep_seconds) if sweep_seconds > 0.0 else np.nan)
        values["seconds_per_rollout_step"].append(float(sweep_seconds / rollout_steps) if rollout_steps > 0 else np.nan)
    return values


def _aggregate_timing_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    repeat_values = _timing_repeat_values(summaries)
    return {
        "timing_repeats": min((len(summary.get("sweep_seconds", [])) for summary in summaries), default=0),
        "total_validation_rollouts": int(sum(int(summary.get("n_rollouts", 0)) for summary in summaries)),
        "total_rollout_steps": int(
            sum(int(summary.get("n_rollouts", 0)) * int(summary.get("t_end", 0)) for summary in summaries)
        ),
        "repeat_values": repeat_values,
        "summaries": {
            metric: _robustness_summary(np.asarray(values, dtype=np.float64))
            for metric, values in repeat_values.items()
        },
    }


def _timing_device_identity(evaluation_platform: str | None = None) -> dict[str, Any]:
    import jax
    return {"platform": platform.platform(),
            "devices": [{"platform": d.platform, "kind": d.device_kind} for d in jax.devices(evaluation_platform)],
            "packages": {name: metadata.version(name) for name in ("jax", "jaxlib", "mujoco", "mujoco-mjx")}}


def _measurement_directory(run_dir: Path, checkpoint: Path, system_config: Path,
                           general_config: dict[str, Any], seed: int, repeats: int) -> Path:
    from src.paper_metrics import checkpoint_sha256
    xml = Path(str(general_config["xml_path"]))
    assets = {"xml": checkpoint_sha256(xml)}
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml)
    compiler = tree.find("compiler")
    meshdir = xml.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    for mesh in tree.findall(".//asset/mesh"):
        if mesh.get("file"):
            path = meshdir / mesh.get("file")
            assets[mesh.get("name", mesh.get("file"))] = checkpoint_sha256(path)
    identity = {"checkpoint": checkpoint_sha256(checkpoint),
                "metadata": checkpoint_sha256(Path(str(checkpoint) + ".meta.json")),
                "system": json.loads(system_config.read_text()), "assets": assets,
                "evaluation": {k: v for k, v in general_config.items()
                               if k not in {"base_path", "checkpoint_path", "eval_path", "log_dir", "generated_config_dir", "xml_path", "base_system_config_path"}},
                "seed": seed, "repeats": repeats, "device": _timing_device_identity(general_config.get("evaluation_platform")),
                "environment": {name: os.environ.get(name) for name in ("XLA_FLAGS", "JAX_ENABLE_X64")}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()
    root = run_dir.parent.parent / "timing" / key
    existing = sorted(p for p in root.glob("measurement_*") if p.is_dir())
    if existing and os.environ.get("ACTA_REMEASURE_TIMING") != "1":
        return existing[-1]
    number = max((int(p.name.split("_")[1]) for p in existing), default=-1) + 1
    return root / f"measurement_{number:03d}"


# ---------------------------------------------------------------------------
# Timing collection helpers
# ---------------------------------------------------------------------------

def _collect_run_inference_timing(
    *,
    run_dir: Path,
    run_id: str,
    qualitative_config: dict[str, Any],
    general_config: dict[str, Any],
    evidence_dir: Path,
) -> dict[str, Any]:
    timing_repeats = int(general_config.get("inference_timing_repeats", 10))
    sources = []
    unavailable = []
    summaries = []
    for fold_name, seed in _configured_validation_pairs(qualitative_config):
        fold_dir = run_dir / "folds" / fold_name
        checkpoint_path = fold_dir / "controller.eqx"
        checkpoint_meta_path = Path(str(checkpoint_path) + ".meta.json")
        system_config_path = fold_dir / "system_config.json"
        source = {"fold": fold_name, "validation_seed": int(seed)}
        if not checkpoint_path.exists() or not system_config_path.exists():
            unavailable.append({**source, "reason": "missing checkpoint or system config"})
            continue
        if not checkpoint_meta_path.exists():
            unavailable.append({**source, "reason": "missing checkpoint metadata"})
            continue
        try:
            output_dir = _measurement_directory(run_dir, checkpoint_path, system_config_path,
                                                general_config, int(seed), timing_repeats)
            output_path = output_dir / "timing_summary.json"
            log_path = output_dir / "timing.log"
            source["path"] = _relative_plot(output_path, evidence_dir)
            summary = (
                read_json_object(output_path)
                if output_path.exists()
                else run_timing_command(
                    checkpoint_path=checkpoint_path,
                    output_dir=output_dir,
                    seed=int(seed),
                    n_rollouts=int(general_config["validation_n_rollouts"]),
                    eval_batch_size=int(general_config["validation_eval_batch_size"]),
                    timing_repeats=timing_repeats,
                    general_config=general_config,
                    log_path=log_path,
                )
            )
        except Exception as exc:  # pragma: no cover - exact backend failures are environment-specific.
            unavailable.append({**source, "reason": f"timing command failed: {exc}"})
            continue
        summary = dict(summary)
        summary.update({
            "run_id": run_id,
            "fold": fold_name,
            "validation_seed": int(seed),
        })
        if not output_path.exists():
            atomic_write_json(output_path, summary)
        summaries.append(summary)
        sources.append(source)

    expected_count = len(_configured_validation_pairs(qualitative_config))
    return {
        "available": len(summaries) == expected_count and expected_count > 0,
        "run_id": run_id,
        "timing_repeats": timing_repeats,
        "aggregate": _aggregate_timing_summaries(summaries) if summaries else {},
        "sources": sources,
        "unavailable": unavailable,
    }


def _collect_inference_timing_diagnostics(
    *,
    run_dirs_by_label: dict[str, tuple[str, Path]],
    qualitative_config: dict[str, Any],
    general_config: dict[str, Any],
    evidence_dir: Path,
) -> dict[str, Any]:
    by_label = {
        label: _collect_run_inference_timing(
            run_dir=run_dir,
            run_id=run_id,
            qualitative_config=qualitative_config,
            general_config=general_config,
            evidence_dir=evidence_dir,
        )
        for label, (run_id, run_dir) in run_dirs_by_label.items()
    }
    return {
        "available": any(entry.get("available") for entry in by_label.values()),
        "timing_repeats": int(general_config.get("inference_timing_repeats", 10)),
        "timing_mode": "closed_loop_mjx_rollout",
        "metrics": list(INFERENCE_TIMING_METRICS),
        "by_label": by_label,
    }


__all__ = [name for name in globals() if not name.startswith("__")]


def main() -> dict[str, Any]:
    """Measure or explicitly remeasure without modifying an already presented review."""
    import argparse
    import prepare
    from campaign.utils import load_qualitative_config, campaign_path, resolve_cli_config_path
    from campaign.utils.records import review_directory
    from campaign.utils.run_state import parse_run_id
    parser = argparse.ArgumentParser(description="Measure checkpoint inference timing.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--experiment")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--remeasure", action="store_true")
    args = parser.parse_args()
    parse_run_id(args.run_id)
    path = resolve_cli_config_path(experiment=args.experiment, config=args.config)
    config = load_qualitative_config(path)
    run_dir = campaign_path(config, "runs_dir") / args.run_id
    previous = os.environ.get("ACTA_REMEASURE_TIMING")
    if args.remeasure:
        os.environ["ACTA_REMEASURE_TIMING"] = "1"
    try:
        result = _collect_run_inference_timing(run_dir=run_dir, run_id=args.run_id, qualitative_config=config,
                                               general_config=prepare.build_config_pars_general(path),
                                               evidence_dir=review_directory(run_dir))
    finally:
        if previous is None:
            os.environ.pop("ACTA_REMEASURE_TIMING", None)
        else:
            os.environ["ACTA_REMEASURE_TIMING"] = previous
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
