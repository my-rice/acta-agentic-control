from __future__ import annotations

from campaign.utils import records as _records

from pathlib import Path
from typing import Any, Callable

import numpy as np

import prepare
from campaign.utils import (
    atomic_write_json,
    campaign_path,
    evidence_id,
    load_qualitative_config,
    parse_run_id,
    read_current_incumbent_pointer,
    read_json_object,
    require_explicit_config_path,
)

from campaign.evidence.bundles import (
    EvalBundle,
    _validate_baseline_run,
    _validate_candidate_run,
    _validate_rollout_count,
    load_eval_bundle,
    verify_pairing,
)


# ---------------------------------------------------------------------------
# Scoring and config helpers
# ---------------------------------------------------------------------------

def _score_rollout(bundle: EvalBundle, rollout_index: int, metric: str) -> float:
    values = bundle.review_diagnostics[metric]
    return float(values[int(rollout_index)])


def _select_extreme(
    paired: dict[tuple[str, int], tuple[EvalBundle, EvalBundle]],
    *,
    metric: str,
    prefer_low: bool,
    excluded: set[tuple[str, int, int]],
) -> tuple[str, int, int]:
    best: tuple[float, str, int, int] | None = None
    for (fold_name, seed), (candidate, incumbent) in paired.items():
        rollout_count = int(candidate.initial_states.shape[0])
        for rollout_index in range(rollout_count):
            if (fold_name, int(seed), int(rollout_index)) in excluded:
                continue
            if metric == "safety_margin":
                value = min(
                    _score_rollout(candidate, rollout_index, metric),
                    _score_rollout(incumbent, rollout_index, metric),
                )
            else:
                value = max(
                    _score_rollout(candidate, rollout_index, metric),
                    _score_rollout(incumbent, rollout_index, metric),
                )
            comparable = value if prefer_low else -value
            item = (comparable, fold_name, int(seed), int(rollout_index))
            if best is None or item < best:
                best = item
    if best is None:
        raise RuntimeError("Cannot select evidence from empty paired rollout set.")
    _, fold_name, seed, rollout_index = best
    return fold_name, seed, rollout_index


def _quantile_index(count: int, quantile: float) -> int:
    if count <= 0:
        raise ValueError("Cannot select a quantile from an empty rollout set.")
    quantile = float(np.clip(float(quantile), 0.0, 1.0))
    return int(round(quantile * float(count - 1)))


def _normalized_review_metric(metric: str) -> str:
    aliases = {
        "min_safety_margin": "safety_margin",
    }
    return aliases.get(str(metric), str(metric))


def _prefer_low_for_metric(metric: str) -> bool:
    return metric == "safety_margin"


def _focused_evidence_limit(qualitative_config: dict[str, Any]) -> int:
    return max(1, int(qualitative_config["human_feedback"]["max_evidence_items_per_review"]))


def _required_video_item_limit(qualitative_config: dict[str, Any]) -> int:
    return max(1, int(qualitative_config["videos"]["max_required_items"]))


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------

def _ranked_paired_rollouts(
    paired: dict[tuple[str, int], tuple[EvalBundle, EvalBundle]],
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for (fold_name, seed), (candidate, incumbent) in paired.items():
        for rollout_index in range(int(candidate.initial_states.shape[0])):
            candidate_score = _score_rollout(candidate, rollout_index, "selection_score")
            incumbent_score = _score_rollout(incumbent, rollout_index, "selection_score")
            safety_margin = min(
                _score_rollout(candidate, rollout_index, "safety_margin"),
                _score_rollout(incumbent, rollout_index, "safety_margin"),
            )
            ranked.append(
                {
                    "fold": fold_name,
                    "seed": int(seed),
                    "rollout_index": int(rollout_index),
                    "paired_score": max(candidate_score, incumbent_score),
                    "candidate_score": candidate_score,
                    "incumbent_score": incumbent_score,
                    "candidate_advantage": incumbent_score - candidate_score,
                    "incumbent_advantage": candidate_score - incumbent_score,
                    "safety_margin": safety_margin,
                }
            )
    if not ranked:
        raise RuntimeError("Cannot select focused evidence from empty paired rollout set.")
    return ranked


def _ranked_single_rollouts(bundles: dict[tuple[str, int], EvalBundle]) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for (fold_name, seed), bundle in bundles.items():
        for rollout_index in range(int(bundle.initial_states.shape[0])):
            ranked.append(
                {
                    "fold": fold_name,
                    "seed": int(seed),
                    "rollout_index": int(rollout_index),
                    "score": _score_rollout(bundle, rollout_index, "selection_score"),
                    "safety_margin": _score_rollout(bundle, rollout_index, "safety_margin"),
                    "final_goal_distance": _score_rollout(bundle, rollout_index, "final_goal_distance"),
                }
            )
    if not ranked:
        raise RuntimeError("Cannot select focused baseline evidence from empty rollout set.")
    return ranked


def _add_unique_focused_spec(
    specs: list[tuple[str, int, int, str, dict[str, Any]]],
    seen: set[tuple[str, int, int]],
    item: dict[str, Any],
    category: str,
    notes: dict[str, Any] | None = None,
) -> bool:
    key = (str(item["fold"]), int(item["seed"]), int(item["rollout_index"]))
    if key in seen:
        return False
    seen.add(key)
    specs.append((key[0], key[1], key[2], category, dict(notes or {})))
    return True


def _add_first_unique_focused_spec(
    specs: list[tuple[str, int, int, str, dict[str, Any]]],
    seen: set[tuple[str, int, int]],
    items: list[dict[str, Any]],
    category: str,
    notes: dict[str, Any] | None = None,
) -> bool:
    for item in items:
        if _add_unique_focused_spec(specs, seen, item, category, notes):
            return True
    return False


def _rank_key(item: dict[str, Any]) -> tuple[str, int, int]:
    return (str(item["fold"]), int(item["seed"]), int(item["rollout_index"]))


def _focused_paired_specs(
    paired: dict[tuple[str, int], tuple[EvalBundle, EvalBundle]],
    *,
    qualitative_config: dict[str, Any],
) -> list[tuple[str, int, int, str, dict[str, Any]]]:
    ranked = _ranked_paired_rollouts(paired)
    limit = _focused_evidence_limit(qualitative_config)
    specs: list[tuple[str, int, int, str, dict[str, Any]]] = []
    seen: set[tuple[str, int, int]] = set()

    score_ordered = sorted(ranked, key=lambda item: item["paired_score"])
    representative_target = _quantile_index(len(score_ordered), 0.50)
    category_targets = [
        (
            "representative",
            [
                item for _rank_index, item in sorted(
                    enumerate(score_ordered),
                    key=lambda pair: (abs(pair[0] - representative_target), pair[1]["paired_score"], *_rank_key(pair[1])),
                )
            ],
            {"basis": "median_paired_difficulty"},
        ),
        ("hard_case", sorted(ranked, key=lambda item: (-item["paired_score"], *_rank_key(item))), {"basis": "highest_paired_difficulty"}),
        (
            "candidate_advantage",
            sorted(ranked, key=lambda item: (-item["candidate_advantage"], item["paired_score"], *_rank_key(item))),
            {"basis": "candidate_lower_selection_score_than_incumbent"},
        ),
        (
            "incumbent_advantage",
            sorted(ranked, key=lambda item: (-item["incumbent_advantage"], item["paired_score"], *_rank_key(item))),
            {"basis": "incumbent_lower_selection_score_than_candidate"},
        ),
        ("safety_or_feedback_focus", sorted(ranked, key=lambda item: (item["safety_margin"], *_rank_key(item))), {"basis": "lowest_safety_margin"}),
    ]
    for category, items, notes in category_targets:
        if len(specs) >= limit:
            break
        _add_first_unique_focused_spec(specs, seen, items, category, notes)

    for item in sorted(ranked, key=lambda item: (-item["paired_score"], *_rank_key(item))):
        if len(specs) >= limit:
            break
        _add_unique_focused_spec(specs, seen, item, "hard_case", {"basis": "deduplicated_hard_case_refill"})
    return specs


def _focused_baseline_specs(
    bundles: dict[tuple[str, int], EvalBundle],
    *,
    qualitative_config: dict[str, Any],
) -> list[tuple[str, int, int, str, dict[str, Any]]]:
    ranked = _ranked_single_rollouts(bundles)
    limit = _focused_evidence_limit(qualitative_config)
    score_ordered = sorted(ranked, key=lambda item: item["score"])
    representative_target = _quantile_index(len(score_ordered), 0.50)
    specs: list[tuple[str, int, int, str, dict[str, Any]]] = []
    seen: set[tuple[str, int, int]] = set()
    category_targets = [
        (
            "representative",
            [
                item for _rank_index, item in sorted(
                    enumerate(score_ordered),
                    key=lambda pair: (abs(pair[0] - representative_target), pair[1]["score"], *_rank_key(pair[1])),
                )
            ],
            {"basis": "median_difficulty"},
        ),
        ("hard_case", sorted(ranked, key=lambda item: (-item["score"], *_rank_key(item))), {"basis": "highest_difficulty"}),
        ("best_case", sorted(ranked, key=lambda item: (item["score"], *_rank_key(item))), {"basis": "lowest_difficulty"}),
        ("worst_safety", sorted(ranked, key=lambda item: (item["safety_margin"], *_rank_key(item))), {"basis": "lowest_safety_margin"}),
        ("worst_goal_distance", sorted(ranked, key=lambda item: (-item["final_goal_distance"], *_rank_key(item))), {"basis": "largest_final_goal_distance"}),
    ]
    for category, items, notes in category_targets:
        if len(specs) >= limit:
            break
        _add_first_unique_focused_spec(specs, seen, items, category, notes)
    for item in sorted(ranked, key=lambda item: (-item["score"], *_rank_key(item))):
        if len(specs) >= limit:
            break
        _add_unique_focused_spec(specs, seen, item, "hard_case", {"basis": "deduplicated_hard_case_refill"})
    return specs


# ---------------------------------------------------------------------------
# Evidence entry helpers
# ---------------------------------------------------------------------------

def _entry_diagnostics(bundle: EvalBundle, rollout_index: int) -> dict[str, float]:
    diagnostics: dict[str, float | None] = {}
    for key, values in sorted(bundle.review_diagnostics.items()):
        value = float(values[int(rollout_index)])
        diagnostics[key] = value if np.isfinite(value) else None
    return diagnostics


def _make_entry(
    *,
    candidate_run_id: str,
    incumbent_run_id: str,
    fold_name: str,
    seed: int,
    rollout_index: int,
    category: str,
    candidate: EvalBundle,
    incumbent: EvalBundle,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id(candidate_run_id, fold_name, rollout_index, category),
        "category": category,
        "fold": fold_name,
        "validation_seed": int(seed),
        "rollout_index": int(rollout_index),
        "selection_notes": {},
        "diagnostics": {
            candidate_run_id: _entry_diagnostics(candidate, rollout_index),
            incumbent_run_id: _entry_diagnostics(incumbent, rollout_index),
        },
    }


def _make_baseline_entry(
    *,
    run_id: str,
    fold_name: str,
    seed: int,
    rollout_index: int,
    category: str,
    bundle: EvalBundle,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id(run_id, fold_name, rollout_index, f"baseline_{category}"),
        "category": category,
        "fold": fold_name,
        "validation_seed": int(seed),
        "rollout_index": int(rollout_index),
        "selection_notes": {},
        "diagnostics": _entry_diagnostics(bundle, rollout_index),
        "source_eval_dir": str(bundle.eval_dir),
    }


def _is_ad_hoc_evidence(item: dict[str, Any]) -> bool:
    notes = item.get("selection_notes", {})
    return str(item.get("category", "")).startswith("requested_") or (
        isinstance(notes, dict) and bool(notes.get("ad_hoc_slug"))
    )


def _ad_hoc_slug(item: dict[str, Any]) -> str:
    notes = item.get("selection_notes", {})
    if isinstance(notes, dict) and notes.get("ad_hoc_slug"):
        return str(notes["ad_hoc_slug"])
    return "requested"


def _ad_hoc_evidence_dir(evidence_dir: Path, item: dict[str, Any]) -> Path:
    return evidence_dir / "ad_hoc" / _ad_hoc_slug(item) / str(item["evidence_id"])


# ---------------------------------------------------------------------------
# Selection commands
# ---------------------------------------------------------------------------

def _build_selection_entries(
    selected_specs: list[tuple[str, int, int, str, dict[str, Any]]],
    *,
    make_entry: Callable[[str, int, int, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Materialize evidence entries from ranked specs, dropping duplicate (fold, seed, rollout) keys."""
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for fold_name, seed, rollout_index, category, notes in selected_specs:
        key = (fold_name, int(seed), int(rollout_index))
        if key in seen:
            continue
        seen.add(key)
        entry = make_entry(fold_name, int(seed), int(rollout_index), category)
        entry["selection_notes"] = dict(notes)
        entries.append(entry)
    return entries


def select_evidence(
    *,
    candidate_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select and archive the focused candidate-vs-incumbent evidence set, pairing rollouts by fold, seed, and index."""
    parse_run_id(candidate_run_id)
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    general_config = prepare.build_config_pars_general(resolved_config_path)
    time_to_goal_radius = float(general_config["time_to_goal_radius"])
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    candidate_run_dir = runs_dir / candidate_run_id
    candidate_state = _validate_candidate_run(candidate_run_dir, candidate_run_id)
    incumbent = read_current_incumbent_pointer(qualitative_config)
    incumbent_run_id = str(incumbent["run_id"])
    if candidate_run_id == incumbent_run_id:
        raise RuntimeError("Cannot select candidate-vs-incumbent evidence for the same run.")
    incumbent_run_dir = runs_dir / incumbent_run_id

    paired: dict[tuple[str, int], tuple[EvalBundle, EvalBundle]] = {}
    pairing_checks = []
    for index, protocol_fold in enumerate(qualitative_config["protocol"]["expected_folds"], start=1):
        fold_name = f"fold_{index}"
        for seed in protocol_fold["validation_seeds"]:
            candidate_bundle = load_eval_bundle(
                candidate_run_dir,
                candidate_run_id,
                fold_name,
                int(seed),
                time_to_goal_radius=time_to_goal_radius,
            )
            incumbent_bundle = load_eval_bundle(
                incumbent_run_dir,
                incumbent_run_id,
                fold_name,
                int(seed),
                time_to_goal_radius=time_to_goal_radius,
            )
            pairing_checks.append(verify_pairing(candidate_bundle, incumbent_bundle))
            paired[(fold_name, int(seed))] = (candidate_bundle, incumbent_bundle)

    selected_specs = _focused_paired_specs(paired, qualitative_config=qualitative_config)

    def _paired_entry(fold_name: str, seed: int, rollout_index: int, category: str) -> dict[str, Any]:
        candidate_bundle, incumbent_bundle = paired[(fold_name, seed)]
        return _make_entry(
            candidate_run_id=candidate_run_id,
            incumbent_run_id=incumbent_run_id,
            fold_name=fold_name,
            seed=seed,
            rollout_index=rollout_index,
            category=category,
            candidate=candidate_bundle,
            incumbent=incumbent_bundle,
        )

    entries = _build_selection_entries(selected_specs, make_entry=_paired_entry)

    selection = {
        "candidate_run": candidate_run_id,
        "incumbent_run": incumbent_run_id,
        "goal_version": int(candidate_state["goal_version"]),
        "evidence_selection_mode": "focused_global",
        "max_evidence_items": _focused_evidence_limit(qualitative_config),
        "pairing": {
            "status": "pass",
            "checks": pairing_checks,
        },
        "evidence": entries,
    }
    output_path = _records.review_directory(candidate_run_dir, create=True) / "selection.json"
    _records.require_draft_review(output_path.parents[3])
    atomic_write_json(output_path, selection)
    return selection


def select_baseline_evidence(
    *,
    baseline_run_id: str,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select and archive the focused single-controller evidence set for the initial baseline run."""
    parse_run_id(baseline_run_id)
    resolved_config_path = require_explicit_config_path(config_path)
    qualitative_config = load_qualitative_config(resolved_config_path)
    general_config = prepare.build_config_pars_general(resolved_config_path)
    time_to_goal_radius = float(general_config["time_to_goal_radius"])
    runs_dir = campaign_path(qualitative_config, "runs_dir")
    run_dir = runs_dir / baseline_run_id
    baseline_state = _validate_baseline_run(run_dir, baseline_run_id)

    bundles: dict[tuple[str, int], EvalBundle] = {}
    for index, protocol_fold in enumerate(qualitative_config["protocol"]["expected_folds"], start=1):
        fold_name = f"fold_{index}"
        for seed in protocol_fold["validation_seeds"]:
            bundle = load_eval_bundle(
                run_dir,
                baseline_run_id,
                fold_name,
                int(seed),
                time_to_goal_radius=time_to_goal_radius,
            )
            _validate_rollout_count(bundle)
            bundles[(fold_name, int(seed))] = bundle

    selected_specs = _focused_baseline_specs(bundles, qualitative_config=qualitative_config)

    def _single_entry(fold_name: str, seed: int, rollout_index: int, category: str) -> dict[str, Any]:
        return _make_baseline_entry(
            run_id=baseline_run_id,
            fold_name=fold_name,
            seed=seed,
            rollout_index=rollout_index,
            category=category,
            bundle=bundles[(fold_name, seed)],
        )

    entries = _build_selection_entries(selected_specs, make_entry=_single_entry)

    selection = {
        "package_kind": "baseline",
        "baseline_run": baseline_run_id,
        "goal_version": int(baseline_state["goal_version"]),
        "evidence_selection_mode": "focused_global",
        "max_evidence_items": _focused_evidence_limit(qualitative_config),
        "evidence": entries,
    }
    output_path = _records.review_directory(run_dir, create=True) / "selection.json"
    _records.require_draft_review(output_path.parents[3])
    atomic_write_json(output_path, selection)
    return selection


# ---------------------------------------------------------------------------
# Selection persistence helpers
# ---------------------------------------------------------------------------

def _load_selection(run_dir: Path, *, baseline: bool = False) -> dict[str, Any]:
    path = _records.review_directory(run_dir) / "selection.json"
    if not path.exists():
        if baseline:
            raise RuntimeError(f"Missing baseline evidence selection at {path}. Run python -m campaign.evidence.review --baseline-run run_000 --select-only first.")
        raise RuntimeError(f"Missing evidence selection at {path}. Run python -m campaign.evidence.review --candidate-run run_NNN --select-only first.")
    selection = read_json_object(path)
    if baseline and selection.get("package_kind") != "baseline":
        raise ValueError("baseline selection.json must have package_kind='baseline'.")
    label = "baseline selection.json" if baseline else "selection.json"
    if "evidence" not in selection or not isinstance(selection["evidence"], list):
        raise ValueError(f"{label} must contain an evidence list.")
    return selection


__all__ = [name for name in globals() if not name.startswith("__")]
