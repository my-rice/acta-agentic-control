from __future__ import annotations

from campaign.utils import records as _records

import os
from pathlib import Path
from typing import Any

import numpy as np



from src.visualize import (
    build_recording_xml,
    build_review_record_args,
    infer_agent_colors_from_model,
    load_trajectory_set,
    record_dataset_to_path,
    record_fps,
)

import prepare
from campaign.utils import (
    campaign_path,
    load_qualitative_config,
    parse_run_id,
    read_json_object,
    require_explicit_config_path,
    atomic_write_json,
)

from campaign.utils.paths import stored_path
from campaign.evidence.constants import BASELINE_LABEL, BASELINE_RUN_ID
from campaign.evidence.bundles import (
    _load_array,
    _mark_baseline_awaiting_feedback_if_ready,
)
from campaign.evidence.plots import (
    _entry_fold_label,
    _entry_run_label,
    _human_label,
    _relative_plot,
)
from campaign.evidence.reports import _write_report
from campaign.evidence.selection import _is_ad_hoc_evidence, _required_video_item_limit, _ad_hoc_evidence_dir


# ---------------------------------------------------------------------------
# Manifest, config, and settings helpers
# ---------------------------------------------------------------------------

def _review_video_title_for_entry(entry: dict[str, Any], controller_label: str, *, baseline: bool = False) -> str:
    category = _human_label(entry.get("category", "evidence"))
    if baseline:
        category = f"Baseline review - {category}"
    return f"{_entry_run_label(entry)} | {_entry_fold_label(entry)} | {category} | {controller_label}"


def _load_manifest(run_dir: Path, *, baseline: bool = False) -> dict[str, Any]:
    path = _records.review_directory(run_dir) / "manifest.json"
    if not path.exists():
        if baseline:
            raise RuntimeError(f"Missing baseline review package at {path}. Run python -m campaign.evidence.review --baseline-run run_000 --package-review first.")
        raise RuntimeError(f"Missing review package at {path}. Run python -m campaign.evidence.review --candidate-run run_NNN --package-review first.")
    manifest = read_json_object(path)
    if baseline and manifest.get("package_kind") != "baseline":
        raise ValueError("baseline manifest.json must have package_kind='baseline'.")
    label = "baseline manifest.json" if baseline else "manifest.json"
    if "evidence" not in manifest or not isinstance(manifest["evidence"], list):
        raise ValueError(f"{label} must contain an evidence list.")
    return manifest


def _load_prepare_config(config_path: str | Path | None = None) -> dict[str, Any]:
    resolved_config_path = require_explicit_config_path(config_path)
    expected = prepare.build_config_pars_general(resolved_config_path)
    try:
        config = prepare.load_config(expected["base_path"])
    except FileNotFoundError as exc:
        raise RuntimeError("Missing cached prepare config. Run prepare.py before packaging videos.") from exc
    # Resolve the XML from this checkout rather than the cached config.
    config["xml_path"] = expected["xml_path"]
    xml_path = Path(str(config["xml_path"]))
    if not xml_path.exists():
        raise RuntimeError(f"Configured MJCF XML path does not exist: {xml_path}")
    return config


def _video_settings(qualitative_config: dict[str, Any]) -> dict[str, Any]:
    videos = qualitative_config.get("videos", {})
    camera = str(videos.get("camera", "orbit"))
    if camera not in {"orbit", "angled", "side", "top_down", "fixed"}:
        raise ValueError(f"Unsupported videos.camera {camera!r}.")
    record_distance = videos.get("record_distance", 4.0)
    if record_distance is not None:
        record_distance = float(record_distance)
    rollouts_per_item = int(videos.get("rollouts_per_item", 4))
    if rollouts_per_item <= 0:
        raise ValueError("videos.rollouts_per_item must be positive.")
    return {
        "playback_speed": float(videos.get("playback_speed", 1.0)),
        "camera": camera,
        "show_traces": bool(videos.get("show_traces", True)),
        "record_width": int(videos.get("record_width", 1920)),
        "record_height": int(videos.get("record_height", 1080)),
        "record_fps": videos.get("record_fps"),
        "record_distance": record_distance,
        "trace_width": float(videos.get("trace_width", 0.004)),
        "trace_z": float(videos.get("trace_z", 0.012)),
        "rollouts_per_item": rollouts_per_item,
    }


def _system_layout_for_video(system_config: dict[str, Any]) -> dict[str, int]:
    return {
        "dof_per_entity": int(system_config["dof_per_entity"]),
        "qpos_dim_per_entity": int(system_config["qpos_dim_per_entity"]),
        "qvel_dim_per_entity": int(system_config["qvel_dim_per_entity"]),
    }


# ---------------------------------------------------------------------------
# Scenario and video plan helpers
# ---------------------------------------------------------------------------

def _trajectory_path_for_manifest_item(manifest_item: dict[str, Any], run_id: str) -> Path:
    source_dirs = manifest_item.get("source_eval_dirs", {})
    if run_id not in source_dirs:
        raise ValueError(f"Manifest evidence item {manifest_item.get('evidence_id')} is missing source for {run_id}.")
    return stored_path(source_dirs[run_id]) / "trajectories.npy"


def _review_video_filename(controller_label: str) -> str:
    return controller_label.replace(" ", "_") + ".mp4"


def _scenario_features(eval_dir: Path) -> np.ndarray:
    initial_states = np.asarray(_load_array(eval_dir / "initial_states.npy"), dtype=np.float64)
    disturbances = np.asarray(_load_array(eval_dir / "disturbances.npy"), dtype=np.float64)
    flat_initial = initial_states.reshape(initial_states.shape[0], -1)
    flat_disturbances = disturbances.reshape(disturbances.shape[0], -1)
    if flat_disturbances.shape[1] == 0:
        return flat_initial
    disturbance_summary = np.column_stack(
        [
            np.mean(flat_disturbances, axis=1),
            np.std(flat_disturbances, axis=1),
            np.max(np.abs(flat_disturbances), axis=1),
        ]
    )
    return np.concatenate([flat_initial, disturbance_summary], axis=1)


def _scenario_companion_rollouts(
    trajectories_path: Path,
    *,
    primary_rollout: int,
    count: int,
) -> list[int]:
    dataset = load_trajectory_set(str(trajectories_path), trajectories_path.parent.name)
    n_rollouts = int(dataset.n_rollouts)
    primary = int(primary_rollout)
    if primary < 0 or primary >= n_rollouts:
        raise ValueError(f"rollout_index={primary} is out of bounds for {n_rollouts} rollouts.")
    limit = min(int(count), n_rollouts)
    selected = [primary]
    if limit <= 1:
        return selected

    try:
        features = _scenario_features(trajectories_path.parent)
        if int(features.shape[0]) != n_rollouts:
            raise ValueError("scenario feature count does not match trajectory count")
        deltas = features - features[primary]
        distances = np.linalg.norm(deltas, axis=1)
        ordered = sorted(
            (float(distance), int(index))
            for index, distance in enumerate(distances)
            if int(index) != primary and np.isfinite(distance)
        )
        candidate_indices = [int(index) for _distance, index in ordered[: max(0, limit - 1)]]
    except (OSError, ValueError):
        stride = max(1, n_rollouts // max(limit, 1))
        candidate_indices = [int((primary + stride * step) % n_rollouts) for step in range(1, limit + 1)]

    for rollout_idx in candidate_indices:
        if len(selected) >= limit:
            break
        if rollout_idx not in selected:
            selected.append(int(rollout_idx))
    for rollout_idx in range(n_rollouts):
        if len(selected) >= limit:
            break
        if rollout_idx not in selected:
            selected.append(int(rollout_idx))
    return selected


def _review_video_plan_for_item(
    *,
    manifest_item: dict[str, Any],
    manifest: dict[str, Any],
    evidence_dir: Path,
    videos_dir: Path,
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    evidence_id_value = str(manifest_item["evidence_id"])
    rollout_index = int(manifest_item["rollout_index"])
    item_videos_dir = (
        _ad_hoc_evidence_dir(evidence_dir, manifest_item) / "videos"
        if _is_ad_hoc_evidence(manifest_item)
        else videos_dir / str(manifest_item["fold"]) / str(manifest_item["category"])
    )
    run_id_by_label = {"Incumbent": str(manifest["incumbent_run"]), "Candidate": str(manifest["candidate_run"])}
    rollout_indices = _scenario_companion_rollouts(
        _trajectory_path_for_manifest_item(manifest_item, run_id_by_label["Incumbent"]),
        primary_rollout=rollout_index,
        count=int(settings["rollouts_per_item"]),
    )
    videos = []
    for controller_label, run_id in run_id_by_label.items():
        trajectories_path = _trajectory_path_for_manifest_item(manifest_item, run_id)
        title = _review_video_title_for_entry(manifest_item, controller_label)
        dataset = load_trajectory_set(str(trajectories_path), title)
        if rollout_index >= dataset.n_rollouts:
            raise ValueError(
                f"{evidence_id_value} rollout_index={rollout_index} is out of bounds for "
                f"{controller_label} with {dataset.n_rollouts} rollouts."
            )
        output_path = item_videos_dir / _review_video_filename(controller_label)
        videos.append({
            "evidence_id": evidence_id_value,
            "controller_label": controller_label,
            "title": title,
            "path": _relative_plot(output_path, evidence_dir),
            "output_path": str(output_path),
            "rollout_index": rollout_index,
            "rollout_indices": list(rollout_indices),
            "trajectories_path": str(trajectories_path),
            "settings": dict(settings),
            "run_id": run_id,
        })
    return videos


def _baseline_video_plan_for_item(
    *,
    manifest_item: dict[str, Any],
    evidence_dir: Path,
    videos_dir: Path,
    settings: dict[str, Any],
) -> dict[str, Any]:
    evidence_id_value = str(manifest_item["evidence_id"])
    rollout_index = int(manifest_item["rollout_index"])
    trajectories_path = stored_path(manifest_item["source_eval_dir"]) / "trajectories.npy"
    title = _review_video_title_for_entry(manifest_item, BASELINE_LABEL, baseline=True)
    dataset = load_trajectory_set(str(trajectories_path), title)
    if rollout_index >= dataset.n_rollouts:
        raise ValueError(
            f"{evidence_id_value} rollout_index={rollout_index} is out of bounds for "
            f"{BASELINE_LABEL} with {dataset.n_rollouts} rollouts."
        )
    rollout_indices = _scenario_companion_rollouts(
        trajectories_path,
        primary_rollout=rollout_index,
        count=int(settings["rollouts_per_item"]),
    )
    item_videos_dir = videos_dir / str(manifest_item["fold"]) / str(manifest_item["category"])
    output_path = item_videos_dir / "Baseline.mp4"
    return {
        "evidence_id": evidence_id_value,
        "controller_label": BASELINE_LABEL,
        "title": title,
        "path": _relative_plot(output_path, evidence_dir),
        "output_path": str(output_path),
        "rollout_index": rollout_index,
        "rollout_indices": list(rollout_indices),
        "trajectories_path": str(trajectories_path),
        "settings": dict(settings),
        "run_id": BASELINE_RUN_ID,
    }


def _selection_score_gap(item: dict[str, Any]) -> float:
    diagnostics = item.get("diagnostics_by_label", {})
    if not isinstance(diagnostics, dict):
        return 0.0
    values = []
    for label in list(diagnostics)[:2]:
        value = diagnostics.get(label, {}).get("selection_score") if isinstance(diagnostics.get(label), dict) else None
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(0.0)
    return abs(values[0] - values[1]) if len(values) == 2 else 0.0


def _video_required_items(manifest: dict[str, Any], qualitative_config: dict[str, Any]) -> list[dict[str, Any]]:
    if not bool(qualitative_config.get("videos", {}).get("enabled", False)):
        return []
    evidence = list(manifest.get("evidence", []))
    ad_hoc_items = [item for item in evidence if _is_ad_hoc_evidence(item)]
    normal_evidence = [item for item in evidence if not _is_ad_hoc_evidence(item)]
    limit = min(len(normal_evidence), _required_video_item_limit(qualitative_config))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(item: dict[str, Any] | None, *, count_limited: bool = True) -> None:
        normal_count = sum(1 for selected_item in selected if not _is_ad_hoc_evidence(selected_item))
        if item is None or (count_limited and normal_count >= limit):
            return
        evidence_id_value = str(item.get("evidence_id", ""))
        if evidence_id_value in seen:
            return
        seen.add(evidence_id_value)
        selected.append(item)

    for item in ad_hoc_items:
        add(item, count_limited=False)
    by_category = {str(item.get("category")): item for item in normal_evidence}
    add(by_category.get("hard_case"))
    if any("diagnostics_by_label" in item for item in normal_evidence):
        add(max(normal_evidence, key=_selection_score_gap, default=None))
    else:
        add(by_category.get("worst_safety") or by_category.get("worst_goal_distance"))
    add(by_category.get("representative"))
    for item in normal_evidence:
        add(item)
    return selected


# ---------------------------------------------------------------------------
# Video status helpers
# ---------------------------------------------------------------------------

def _with_video_statuses(manifest: dict[str, Any], qualitative_config: dict[str, Any]) -> dict[str, Any]:
    next_manifest = dict(manifest)
    required_ids = {
        str(item["evidence_id"])
        for item in _video_required_items(next_manifest, qualitative_config)
    }
    for item in next_manifest.get("evidence", []):
        item["video_status"] = "required" if str(item.get("evidence_id")) in required_ids else "skipped"
    return next_manifest


# ---------------------------------------------------------------------------
# Video planning commands
# ---------------------------------------------------------------------------


def _reuse_recorded_video_paths(manifest: dict[str, Any], evidence_dir: Path,
                                settings: dict[str, Any], videos: list[dict[str, Any]]) -> None:
    package = manifest.get("video_package", {})
    if package.get("status") != "complete" or package.get("settings") != settings:
        return
    recorded = {(str(item["evidence_id"]), str(video["controller_label"])): video
                for item in manifest.get("evidence", []) for video in item.get("videos", [])}
    for video in videos:
        previous = recorded.get((str(video["evidence_id"]), str(video["controller_label"])))
        if previous is not None:
            video["path"] = previous["path"]
            video["output_path"] = str((evidence_dir / previous["path"]).resolve())


def plan_review_videos(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Plan the required candidate-vs-incumbent review videos from the packaged manifest, without rendering them."""
    parse_run_id(candidate_run_id)
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    candidate_run_dir = runs_dir / candidate_run_id
    manifest = _load_manifest(candidate_run_dir)
    if str(manifest.get("candidate_run")) != candidate_run_id:
        raise ValueError("manifest.json candidate_run does not match requested run.")
    prepare_config = _load_prepare_config(config_path)
    settings = _video_settings(qualitative_config)
    evidence_dir = _records.review_directory(candidate_run_dir)
    videos_dir = evidence_dir / "videos"
    planned_videos = []
    required_items = _video_required_items(manifest, qualitative_config)
    required_ids = {str(item["evidence_id"]) for item in required_items}
    for item in required_items:
        planned_videos.extend(
            _review_video_plan_for_item(
                manifest_item=item,
                manifest=manifest,
                evidence_dir=evidence_dir,
                videos_dir=videos_dir,
                settings=settings,
            )
        )
    _reuse_recorded_video_paths(manifest, evidence_dir, settings, planned_videos)
    return {
        "candidate_run": candidate_run_id,
        "videos_dir": "videos",
        "xml_path": str(prepare_config["xml_path"]),
        "settings": settings,
        "required_evidence_ids": [str(item["evidence_id"]) for item in required_items],
        "skipped_evidence_ids": [
            str(item["evidence_id"]) for item in manifest["evidence"]
            if str(item["evidence_id"]) not in required_ids
        ],
        "videos": planned_videos,
    }


def plan_baseline_videos(
    *,
    baseline_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Plan the required single-controller baseline review videos from the packaged manifest, without rendering them."""
    parse_run_id(baseline_run_id)
    if baseline_run_id != BASELINE_RUN_ID:
        raise RuntimeError(f"Baseline videos only support {BASELINE_RUN_ID}.")
    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / baseline_run_id
    manifest = _load_manifest(run_dir, baseline=True)
    if str(manifest.get("baseline_run")) != baseline_run_id:
        raise ValueError("baseline manifest.json baseline_run does not match requested run.")
    prepare_config = _load_prepare_config(config_path)
    settings = _video_settings(qualitative_config)
    evidence_dir = _records.review_directory(run_dir)
    videos_dir = evidence_dir / "videos"
    required_items = _video_required_items(manifest, qualitative_config)
    required_ids = {str(item["evidence_id"]) for item in required_items}
    planned_videos = [
        _baseline_video_plan_for_item(
            manifest_item=item,
            evidence_dir=evidence_dir,
            videos_dir=videos_dir,
            settings=settings,
        )
        for item in required_items
    ]
    _reuse_recorded_video_paths(manifest, evidence_dir, settings, planned_videos)
    return {
        "package_kind": "baseline",
        "baseline_run": baseline_run_id,
        "videos_dir": "videos",
        "xml_path": str(prepare_config["xml_path"]),
        "settings": settings,
        "required_evidence_ids": [str(item["evidence_id"]) for item in required_items],
        "skipped_evidence_ids": [
            str(item["evidence_id"]) for item in manifest["evidence"]
            if str(item["evidence_id"]) not in required_ids
        ],
        "videos": planned_videos,
    }


# ---------------------------------------------------------------------------
# Rendering and manifest finalization helpers
# ---------------------------------------------------------------------------

def _render_review_video(video: dict[str, Any], *, xml_path: Path) -> None:
    trajectories_path = Path(str(video["trajectories_path"]))
    eval_dir = trajectories_path.parent
    system_config = read_json_object(eval_dir.parents[1] / "system_config.json")
    layout = _system_layout_for_video(system_config)
    settings = video["settings"]
    args = build_review_record_args(
        playback_speed=float(settings["playback_speed"]),
        camera=str(settings["camera"]),
        show_traces=bool(settings["show_traces"]),
        record_width=int(settings["record_width"]),
        record_height=int(settings["record_height"]),
        record_fps_value=settings["record_fps"],
        record_distance=settings["record_distance"],
        trace_width=float(settings["trace_width"]),
        trace_z=float(settings["trace_z"]),
    )
    temp_xml_path: Path | None = None
    try:
        import mujoco

        temp_xml_path = build_recording_xml(
            xml_path,
            offwidth=int(args.record_width),
            offheight=int(args.record_height),
        )
        model = mujoco.MjModel.from_xml_path(str(temp_xml_path))
        qpos_dim = layout["qpos_dim_per_entity"]
        qvel_dim = layout["qvel_dim_per_entity"]
        n_agents = model.nq // qpos_dim
        agent_colors = infer_agent_colors_from_model(
            model,
            n_agents=n_agents,
            qpos_dim_per_entity=qpos_dim,
            alpha=float(args.trace_alpha),
        )
        dataset = load_trajectory_set(str(trajectories_path), str(video["title"]))
        fps = record_fps(model, args)
        rollout_indices = [int(index) for index in video["rollout_indices"]]
        record_dataset_to_path(
            path=Path(str(video["output_path"])),
            model=model,
            dataset=dataset,
            rollout_ids=rollout_indices,
            args=args,
            dof_per_entity=int(layout["dof_per_entity"]),
            qpos_dim_per_entity=qpos_dim,
            qvel_dim_per_entity=qvel_dim,
            agent_colors=agent_colors,
            fps=fps,
        )
    finally:
        if temp_xml_path is not None:
            try:
                os.remove(temp_xml_path)
            except OSError:
                pass


def _manifest_video_entries(video_plan: dict[str, Any], evidence_id_value: str) -> list[dict[str, Any]]:
    return [
        {
            "controller_label": video["controller_label"],
            "title": video["title"],
            "path": video["path"],
            "rollout_index": int(video["rollout_index"]),
            "rollout_indices": [int(index) for index in video["rollout_indices"]],
            "settings": video["settings"],
        }
        for video in video_plan["videos"]
        if video["evidence_id"] == evidence_id_value
    ]


def _finalize_video_package(
    *,
    manifest: dict[str, Any],
    video_plan: dict[str, Any],
    evidence_dir: Path,
) -> None:
    """Render planned videos and update the manifest video statuses and report."""
    _records.require_draft_review(evidence_dir.parents[2])
    xml_path = Path(str(video_plan["xml_path"]))
    for video in video_plan["videos"]:
        Path(str(video["output_path"])).parent.mkdir(parents=True, exist_ok=True)
        _render_review_video(video, xml_path=xml_path)
        if not Path(str(video["output_path"])).exists():
            raise RuntimeError(f"Video renderer did not produce expected output: {video['output_path']}")

    required_ids = set(video_plan["required_evidence_ids"])
    for item in manifest["evidence"]:
        item["videos"] = _manifest_video_entries(video_plan, str(item["evidence_id"]))
        item["video_status"] = "complete" if str(item["evidence_id"]) in required_ids else "skipped"
    manifest["video_package"] = {
        "status": "complete",
        "videos_dir": video_plan["videos_dir"],
        "settings": video_plan["settings"],
        "count": len(video_plan["videos"]),
        "required_evidence_ids": list(video_plan["required_evidence_ids"]),
        "skipped_evidence_ids": list(video_plan["skipped_evidence_ids"]),
    }
    atomic_write_json(evidence_dir / "manifest.json", manifest)
    _write_report(evidence_dir / "report.md", manifest)


# ---------------------------------------------------------------------------
# Video packaging commands
# ---------------------------------------------------------------------------

def package_videos(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Render the planned review videos, then update the run's manifest and report (no-op on dry_run)."""
    video_plan = plan_review_videos(candidate_run_id=candidate_run_id, config_path=config_path)
    if dry_run:
        return video_plan

    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    candidate_run_dir = runs_dir / candidate_run_id
    evidence_dir = _records.review_directory(candidate_run_dir)
    manifest = _load_manifest(candidate_run_dir)
    video_package = manifest.get("video_package", {})
    if video_package.get("status") == "complete" and video_package.get("settings") == video_plan["settings"] and all(
        Path(str(video["output_path"])).exists() for video in video_plan["videos"]
    ):
        return video_plan

    _finalize_video_package(
        manifest=manifest,
        video_plan=video_plan,
        evidence_dir=evidence_dir,
    )
    return video_plan


def package_baseline_videos(
    *,
    baseline_run_id: str,
    config_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Render the planned baseline videos, then update the run's manifest and report (no-op on dry_run)."""
    video_plan = plan_baseline_videos(baseline_run_id=baseline_run_id, config_path=config_path)
    if dry_run:
        return video_plan

    qualitative_config = load_qualitative_config(require_explicit_config_path(config_path))
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / baseline_run_id
    evidence_dir = _records.review_directory(run_dir)
    manifest = _load_manifest(run_dir, baseline=True)
    video_package = manifest.get("video_package", {})
    if video_package.get("status") == "complete" and video_package.get("settings") == video_plan["settings"] and all(
        Path(str(video["output_path"])).exists() for video in video_plan["videos"]
    ):
        _mark_baseline_awaiting_feedback_if_ready(
            run_dir=run_dir,
            qualitative_config=qualitative_config,
            manifest=manifest,
        )
        return video_plan

    _finalize_video_package(
        manifest=manifest,
        video_plan=video_plan,
        evidence_dir=evidence_dir,
    )
    _mark_baseline_awaiting_feedback_if_ready(
        run_dir=run_dir,
        qualitative_config=qualitative_config,
        manifest=manifest,
    )
    return video_plan


__all__ = [name for name in globals() if not name.startswith("__")]
