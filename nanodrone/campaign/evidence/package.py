from __future__ import annotations

from campaign.utils import records as _records

from pathlib import Path
from typing import Any

import prepare
from campaign.utils import (
    append_run_status,
    atomic_write_json,
    atomic_write_text,
    campaign_path,
    load_qualitative_config,
    parse_run_id,
    read_json_object,
    read_run_state,
    require_explicit_config_path,
)

from campaign.evidence.constants import (
    AGGREGATE_SCOPE,
    BASELINE_LABEL,
    PACKAGE_VERSION,
)
from campaign.evidence.bundles import (
    EvalBundle,
    _cached_eval_bundle,
    _mark_baseline_awaiting_feedback_if_ready,
    _validate_baseline_run,
    _validate_candidate_run,
    _validate_rollout_count,
    load_eval_bundle,
    verify_pairing,
)
from campaign.evidence.selection import (
    _ad_hoc_evidence_dir,
    _is_ad_hoc_evidence,
    _load_selection,
    _make_entry,
    _normalized_review_metric,
    _prefer_low_for_metric,
    _select_extreme,
)
from campaign.evidence.plots import (
    _collect_learning_curve_evidence,
    _make_aggregate_plots,
    _make_evidence_plots,
)
from campaign.evidence.reports import (
    _baseline_feedback_prompt_text,
    _label_diagnostics,
    _validation_diagnostics_by_label,
    _validation_diagnostics_for_baseline,
    _write_report,
)
from campaign.evidence.timing import _collect_inference_timing_diagnostics
from campaign.evidence.videos import _with_video_statuses


# ---------------------------------------------------------------------------
# Review manifest cache helpers
# ---------------------------------------------------------------------------

def _latest_matching_review_manifest(
    evidence_dir: Path,
    selection: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the current review manifest if it already matches this selection, or None if a fresh package is needed."""
    latest = evidence_dir
    if not (latest / "manifest.json").exists():
        return None
    latest_manifest = read_json_object(latest / "manifest.json")
    if (
        int(latest_manifest["package_version"]) == PACKAGE_VERSION
        and latest_manifest.get("metric_definitions", {}).get("aggregate_scope") == AGGREGATE_SCOPE
        and read_json_object(latest / "selection.json") == selection
    ):
        return latest_manifest
    return None


# ---------------------------------------------------------------------------
# Review packaging commands
# ---------------------------------------------------------------------------

def package_review(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Package the candidate-vs-incumbent review evidence (plots, aggregates, reports, manifest) from the archived selection."""
    parse_run_id(candidate_run_id)
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    general_config = prepare.build_config_pars_general(resolved_config_path)
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    candidate_run_dir = runs_dir / candidate_run_id
    candidate_state = _validate_candidate_run(candidate_run_dir, candidate_run_id)
    selection = _load_selection(candidate_run_dir)
    if str(selection.get("candidate_run")) != candidate_run_id:
        raise ValueError("selection.json candidate_run does not match requested run.")
    incumbent_run_id = str(selection["incumbent_run"])
    incumbent_run_dir = runs_dir / incumbent_run_id
    incumbent_state = read_run_state(incumbent_run_dir / "run.json")
    return _package_controllers(
        kind="candidate",
        selection=selection,
        primary_run_id=candidate_run_id,
        primary_run_dir=candidate_run_dir,
        primary_state=candidate_state,
        incumbent_run_id=incumbent_run_id,
        incumbent_run_dir=incumbent_run_dir,
        incumbent_state=incumbent_state,
        qualitative_config=qualitative_config,
        general_config=general_config,
    )


def package_baseline_review(
    *,
    baseline_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Package the single-controller baseline review evidence (plots, aggregates, report, manifest) from the archived selection."""
    parse_run_id(baseline_run_id)
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    general_config = prepare.build_config_pars_general(resolved_config_path)
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / baseline_run_id
    baseline_state = _validate_baseline_run(run_dir, baseline_run_id)
    selection = _load_selection(run_dir, baseline=True)
    if str(selection.get("baseline_run")) != baseline_run_id:
        raise ValueError("baseline selection.json baseline_run does not match requested run.")
    return _package_controllers(
        kind="baseline",
        selection=selection,
        primary_run_id=baseline_run_id,
        primary_run_dir=run_dir,
        primary_state=baseline_state,
        incumbent_run_id=None,
        incumbent_run_dir=None,
        incumbent_state=None,
        qualitative_config=qualitative_config,
        general_config=general_config,
    )


def _package_controllers(
    *,
    kind: str,
    selection: dict[str, Any],
    primary_run_id: str,
    primary_run_dir: Path,
    primary_state: dict[str, Any],
    incumbent_run_id: str | None,
    incumbent_run_dir: Path | None,
    incumbent_state: dict[str, Any] | None,
    qualitative_config: dict[str, Any],
    general_config: dict[str, Any],
) -> dict[str, Any]:
    """Shared review-packaging pipeline for one (baseline) or two (candidate vs incumbent) controllers.

    kind is "baseline" (single controller, flat manifest) or "candidate" (paired
    candidate-vs-incumbent, label-keyed manifest).
    """
    baseline = kind == "baseline"
    time_to_goal_radius = float(general_config["time_to_goal_radius"])
    evidence_dir = _records.review_directory(primary_run_dir)
    cached_manifest = _latest_matching_review_manifest(evidence_dir, selection)
    if cached_manifest is not None:
        if baseline:
            _mark_baseline_awaiting_feedback_if_ready(
                run_dir=primary_run_dir,
                qualitative_config=qualitative_config,
                manifest=cached_manifest,
            )
        return cached_manifest

    _records.require_draft_review(primary_run_dir)
    plots_dir = evidence_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    guardrails_path = primary_run_dir / "guardrails.json"
    guardrails = read_json_object(guardrails_path)
    evidence_items = []
    bundle_cache: dict[tuple[str, str, int], EvalBundle] = {}
    for entry in selection["evidence"]:
        fold_name = str(entry["fold"])
        seed = int(entry["validation_seed"])
        rollout_index = int(entry["rollout_index"])
        primary_bundle = _cached_eval_bundle(
            bundle_cache,
            primary_run_dir,
            primary_run_id,
            fold_name,
            seed,
            time_to_goal_radius=time_to_goal_radius,
        )
        if baseline:
            _validate_rollout_count(primary_bundle)
            plots, unavailable = _make_evidence_plots(
                entry=entry,
                plot_bundles_by_label={BASELINE_LABEL: primary_bundle},
                plots_dir=plots_dir / fold_name / str(entry["category"]),
                evidence_dir=evidence_dir,
                qualitative_config=qualitative_config,
                time_to_goal_radius=time_to_goal_radius,
                baseline=True,
            )
            evidence_items.append({
                "evidence_id": entry["evidence_id"],
                "category": entry["category"],
                "fold": fold_name,
                "validation_seed": seed,
                "rollout_index": rollout_index,
                "selection_notes": dict(entry.get("selection_notes", {})),
                "diagnostics": dict(entry["diagnostics"]),
                "source_eval_dir": str(primary_bundle.eval_dir),
                "plots": plots,
                "unavailable_plots": unavailable,
            })
        else:
            incumbent_bundle = _cached_eval_bundle(
                bundle_cache,
                incumbent_run_dir,
                incumbent_run_id,
                fold_name,
                seed,
                time_to_goal_radius=time_to_goal_radius,
            )
            verify_pairing(primary_bundle, incumbent_bundle)
            plots, unavailable = _make_evidence_plots(
                entry=entry,
                plot_bundles_by_label={"Incumbent": incumbent_bundle, "Candidate": primary_bundle},
                plots_dir=(
                    _ad_hoc_evidence_dir(evidence_dir, entry) / "plots"
                    if _is_ad_hoc_evidence(entry)
                    else plots_dir / fold_name / str(entry["category"])
                ),
                evidence_dir=evidence_dir,
                qualitative_config=qualitative_config,
                time_to_goal_radius=time_to_goal_radius,
            )
            evidence_items.append({
                "evidence_id": entry["evidence_id"],
                "category": entry["category"],
                "fold": fold_name,
                "validation_seed": seed,
                "rollout_index": rollout_index,
                "selection_notes": dict(entry.get("selection_notes", {})),
                "diagnostics_by_label": _label_diagnostics(
                    entry,
                    candidate_run_id=primary_run_id,
                    incumbent_run_id=incumbent_run_id,
                ),
                "source_eval_dirs": {
                    primary_run_id: str(primary_bundle.eval_dir),
                    incumbent_run_id: str(incumbent_bundle.eval_dir),
                },
                "plots": plots,
                "unavailable_plots": unavailable,
            })

    if baseline:
        aggregate_run_dirs = {BASELINE_LABEL: primary_run_dir}
    else:
        aggregate_run_dirs = {"Candidate": primary_run_dir, "Incumbent": incumbent_run_dir}
    aggregate_plots, _aggregate_values, aggregate_summaries, metric_definitions = _make_aggregate_plots(
        qualitative_config=qualitative_config,
        run_dirs_by_label=aggregate_run_dirs,
        plots_dir=plots_dir,
        evidence_dir=evidence_dir,
        time_to_goal_radius=time_to_goal_radius,
        bundle_cache=bundle_cache,
    )
    if baseline:
        learning_run_dirs = {BASELINE_LABEL: primary_run_dir}
        learning_title = "Baseline learning curves"
        timing_run_dirs = {BASELINE_LABEL: (primary_run_id, primary_run_dir)}
    else:
        learning_run_dirs = {"Incumbent": incumbent_run_dir, "Candidate": primary_run_dir}
        learning_title = "Learning curves"
        timing_run_dirs = {
            "Incumbent": (incumbent_run_id, incumbent_run_dir),
            "Candidate": (primary_run_id, primary_run_dir),
        }
    learning_curves = _collect_learning_curve_evidence(
        run_dirs_by_label=learning_run_dirs,
        plots_dir=plots_dir,
        evidence_dir=evidence_dir,
        title=learning_title,
    )
    inference_timing = _collect_inference_timing_diagnostics(
        run_dirs_by_label=timing_run_dirs,
        qualitative_config=qualitative_config,
        general_config=general_config,
        evidence_dir=evidence_dir,
    )
    review_id = evidence_dir.name
    if baseline:
        aggregate_summary = aggregate_summaries[BASELINE_LABEL]
        manifest = {
            "package_version": PACKAGE_VERSION,
            "package_kind": "baseline",
            "evidence_selection_mode": str(selection.get("evidence_selection_mode", "focused_global")),
            "max_evidence_items": int(selection.get("max_evidence_items", len(selection["evidence"]))),
            "review_revision": review_id,
            "baseline_run": primary_run_id,
            "goal_version": int(selection["goal_version"]),
            "selection_path": "selection.json",
            "report_path": "report.md",
            "plots_dir": "plots",
            "guardrails": {
                "status": guardrails.get("status", primary_state.get("guardrail_status")),
                "path": str(guardrails_path),
            },
            "timed_out_folds": list(primary_state.get("timed_out_folds", [])),
            "validation_summary_path": str(primary_run_dir / "seed_validation_summary.json"),
            "validation_diagnostics": _validation_diagnostics_for_baseline(
                primary_state,
                primary_run_dir / "seed_validation_summary.json",
            ),
            "metric_definitions": metric_definitions,
            "aggregate_metrics": aggregate_summary,
            "robustness_summary": {
                metric: values
                for metric, values in aggregate_summary.items()
                if isinstance(values, dict) and metric != "success_counts"
            },
            "evidence": evidence_items,
            "aggregate_plots": aggregate_plots,
            "inference_timing_diagnostics": inference_timing,
            "learning_curves": learning_curves,
        }
    else:
        manifest = {
            "package_version": PACKAGE_VERSION,
            "evidence_selection_mode": str(selection.get("evidence_selection_mode", "focused_global")),
            "max_evidence_items": int(selection.get("max_evidence_items", len(selection["evidence"]))),
            "review_revision": review_id,
            "candidate_run": primary_run_id,
            "incumbent_run": incumbent_run_id,
            "goal_version": int(selection["goal_version"]),
            "selection_path": "selection.json",
            "report_path": "report.md",
            "plots_dir": "plots",
            "pairing": selection["pairing"],
            "guardrails": {
                "status": guardrails.get("status", primary_state.get("guardrail_status")),
                "path": str(guardrails_path),
            },
            "validation_summaries": {
                primary_run_id: str(primary_run_dir / "seed_validation_summary.json"),
                incumbent_run_id: str(incumbent_run_dir / "seed_validation_summary.json"),
            },
            "validation_diagnostics": _validation_diagnostics_by_label(
                primary_state,
                incumbent_state,
                primary_run_id,
                incumbent_run_id,
                candidate_summary_path=primary_run_dir / "seed_validation_summary.json",
                incumbent_summary_path=incumbent_run_dir / "seed_validation_summary.json",
            ),
            "metric_definitions": metric_definitions,
            "aggregate_metrics_by_label": aggregate_summaries,
            "robustness_summary_by_label": {
                label: {
                    metric: values
                    for metric, values in summary.items()
                    if isinstance(values, dict) and metric != "success_counts"
                }
                for label, summary in aggregate_summaries.items()
            },
            "evidence": evidence_items,
            "aggregate_plots": aggregate_plots,
            "inference_timing_diagnostics": inference_timing,
            "learning_curves": learning_curves,
        }
    manifest = _with_video_statuses(manifest, qualitative_config)
    atomic_write_json(evidence_dir / "manifest.json", manifest)
    _write_report(evidence_dir / "report.md", manifest)
    if baseline:
        atomic_write_text(
            primary_run_dir / "baseline_feedback_prompt.md",
            _baseline_feedback_prompt_text(evidence_dir / "report.md"),
        )
    manifest = read_json_object(evidence_dir / "manifest.json")
    if baseline:
        _mark_baseline_awaiting_feedback_if_ready(
            run_dir=primary_run_dir,
            qualitative_config=qualitative_config,
            manifest=manifest,
        )
    return manifest


# ---------------------------------------------------------------------------
# Supplemental evidence packaging commands
# ---------------------------------------------------------------------------

def package_requested_evidence(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Append deterministic, previously unseen rollout evidence requested by the latest feedback, then repackage the review and return the run to awaiting_feedback."""
    parse_run_id(candidate_run_id)
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    general_config = prepare.build_config_pars_general(resolved_config_path)
    time_to_goal_radius = float(general_config["time_to_goal_radius"])
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / candidate_run_id
    state = read_run_state(run_dir / "run.json")
    if str(state.get("status")) != "awaiting_more_evidence":
        raise RuntimeError("Run must be awaiting_more_evidence before supplemental evidence is packaged.")
    feedback = read_json_object(_records.feedback_record(run_dir))
    requests = feedback.get("requested_evidence", [])
    if not isinstance(requests, list) or not requests:
        raise RuntimeError("needs_more_evidence requires at least one structured requested_evidence item.")
    directory = _records.review_directory(run_dir)
    if not (directory / "selection.json").exists() and not state.get("review_frozen", False):
        previous = state.get("previous_review_revision")
        if previous is None:
            raise RuntimeError("Missing selection for supplemental review recovery.")
        selection = read_json_object(run_dir / "evidence/reviews" / previous / "selection.json")
    else:
        selection = _load_selection(run_dir)
    if selection.get("requested_by_feedback_id") == feedback.get("feedback_id"):
        additions = [item["evidence_id"] for item in selection["evidence"]
                     if item.get("selection_notes", {}).get("ad_hoc_slug") == feedback["feedback_id"]]
        return _finish_requested_review(candidate_run_id=candidate_run_id, config_path=config_path,
                                        qualitative_config=qualitative_config, run_dir=run_dir, additions=additions)
    incumbent_run_id = str(selection["incumbent_run"])
    incumbent_dir = runs_dir / incumbent_run_id
    paired: dict[tuple[str, int], tuple[EvalBundle, EvalBundle]] = {}
    for index, protocol_fold in enumerate(qualitative_config["protocol"]["expected_folds"], start=1):
        fold_name = f"fold_{index}"
        for seed in protocol_fold["validation_seeds"]:
            candidate = load_eval_bundle(
                run_dir,
                candidate_run_id,
                fold_name,
                int(seed),
                time_to_goal_radius=time_to_goal_radius,
            )
            incumbent = load_eval_bundle(
                incumbent_dir,
                incumbent_run_id,
                fold_name,
                int(seed),
                time_to_goal_radius=time_to_goal_radius,
            )
            verify_pairing(candidate, incumbent)
            paired[(fold_name, int(seed))] = (candidate, incumbent)
    excluded = {
        (str(item["fold"]), int(item["validation_seed"]), int(item["rollout_index"]))
        for item in selection["evidence"]
    }
    mapping = qualitative_config["evidence"].get("feedback_axis_mapping", {})
    sample, _ = next(iter(paired.values()))
    additions = []
    for request in requests:
        if not isinstance(request, dict) or not isinstance(request.get("axis"), str):
            raise ValueError("Each requested_evidence item must contain an axis string.")
        axis = str(request["axis"])
        if axis not in mapping:
            raise RuntimeError(f"Requested evidence axis {axis!r} is not configured.")
        metric = _normalized_review_metric(str(mapping[axis]))
        if metric not in sample.review_diagnostics:
            raise RuntimeError(f"Diagnostics for requested evidence axis {axis!r} are not implemented ({metric!r}).")
        fold_name, seed, rollout_index = _select_extreme(
            paired, metric=metric, prefer_low=_prefer_low_for_metric(metric), excluded=excluded
        )
        excluded.add((fold_name, seed, rollout_index))
        candidate, incumbent = paired[(fold_name, seed)]
        entry = _make_entry(
            candidate_run_id=candidate_run_id,
            incumbent_run_id=incumbent_run_id,
            fold_name=fold_name,
            seed=seed,
            rollout_index=rollout_index,
            category=f"requested_{axis}",
            candidate=candidate,
            incumbent=incumbent,
        )
        entry["selection_notes"] = {
            "ad_hoc_slug": str(feedback.get("feedback_id", "requested")),
            "requested_axis": axis,
            "reason": str(request.get("reason", "")),
        }
        selection["evidence"].append(entry)
        additions.append(entry["evidence_id"])
    if state.get("review_frozen", False):
        _records.review_directory(run_dir, create=True, new=True)
    selection["requested_by_feedback_id"] = str(feedback["feedback_id"])
    atomic_write_json(_records.review_directory(run_dir) / "selection.json", selection)
    return _finish_requested_review(candidate_run_id=candidate_run_id, config_path=config_path,
                                    qualitative_config=qualitative_config, run_dir=run_dir, additions=additions)

def _finish_requested_review(*, candidate_run_id: str, config_path: str | Path | None,
                             qualitative_config: dict[str, Any], run_dir: Path,
                             additions: list[str]) -> dict[str, Any]:
    manifest = package_review(candidate_run_id=candidate_run_id, config_path=config_path)
    if bool(qualitative_config.get("videos", {}).get("enabled", False)):
        from campaign.evidence.videos import package_videos
        package_videos(candidate_run_id=candidate_run_id, config_path=config_path)
    _records.freeze_review(run_dir)
    now_state = read_run_state(run_dir / "run.json")
    review_revisions = list(now_state.get("review_revisions", []))
    review_revisions.append(manifest["review_revision"])
    append_run_status(
        run_dir / "run.json",
        now_state,
        "awaiting_feedback",
        {
            "review_revision": manifest["review_revision"],
            "review_revisions": review_revisions,
        },
        dedup=False,
        allow_overwrite=True,
    )
    return {"status": "awaiting_feedback", "review_revision": manifest["review_revision"], "added_evidence_ids": additions}
