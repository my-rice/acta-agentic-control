"""Canonical feedback, decision, and review locations for a campaign run."""
from __future__ import annotations

from pathlib import Path
import re
import os
import shutil
import tempfile
from campaign.utils.artifacts import atomic_write_json, read_json_object

FEEDBACK_ID = re.compile(r"feedback_[0-9]{4,}\Z")
REVIEW_ID = re.compile(r"review_[0-9]{3,}\Z")


def _state(run_dir: Path) -> dict:
    path = Path(run_dir) / "run.json"
    return read_json_object(path) if path.exists() else {}


def _identifier(value: str, pattern: re.Pattern) -> str:
    if not pattern.fullmatch(str(value)):
        raise ValueError(f"Invalid record identifier: {value!r}")
    return str(value)


def feedback_record(run_dir: Path) -> Path:
    identifier = _state(run_dir).get("current_feedback_id")
    if identifier is None:
        return Path(run_dir) / "feedback_events" / "__missing__" / "feedback.json"
    return Path(run_dir) / "feedback_events" / _identifier(identifier, FEEDBACK_ID) / "feedback.json"


def raw_feedback_record(run_dir: Path) -> Path:
    return feedback_record(run_dir).with_name("raw.md")


def decision_record(run_dir: Path) -> Path:
    identifier = _state(run_dir).get("current_decision_feedback_id")
    if identifier is None:
        return Path(run_dir) / "decision_events" / "__missing__.json"
    return Path(run_dir) / "decision_events" / (_identifier(identifier, FEEDBACK_ID) + ".json")


def review_directory(run_dir: Path, *, create: bool = False, new: bool = False) -> Path:
    run_dir = Path(run_dir)
    state = _state(run_dir)
    identifier = state.get("current_review_revision")
    if new or identifier is None and create:
        existing = [int(p.name.split("_")[1]) for p in (run_dir / "evidence/reviews").glob("review_*")
                    if p.is_dir() and REVIEW_ID.fullmatch(p.name)]
        identifier = f"review_{max(existing, default=-1) + 1:03d}"
        directory = run_dir / "evidence/reviews" / identifier
        directory.mkdir(parents=True, exist_ok=False)
        if new and state.get("current_review_revision"):
            state["previous_review_revision"] = state["current_review_revision"]
        state["current_review_revision"] = identifier
        state["review_frozen"] = False
        try:
            atomic_write_json(run_dir / "run.json", state)
        except BaseException:
            directory.rmdir()
            raise
    if identifier is None:
        return run_dir / "evidence/reviews/__missing__"
    return run_dir / "evidence/reviews" / _identifier(identifier, REVIEW_ID)


def require_draft_review(run_dir: Path) -> None:
    if _state(run_dir).get("review_frozen", False):
        raise RuntimeError("Presented reviews are immutable; create supplemental evidence for a new review.")


def freeze_review(run_dir: Path) -> None:
    state = _state(run_dir)
    directory = review_directory(run_dir)
    for name in ("selection.json", "manifest.json", "report.md"):
        if not (directory / name).is_file():
            raise RuntimeError(f"Incomplete review: missing {name}")
    manifest = read_json_object(directory / "manifest.json")
    package = manifest.get("video_package", {})
    if package.get("status") not in {None, "complete"}:
        raise RuntimeError("Required review videos are incomplete.")
    required = set(package.get("required_evidence_ids", []))
    for item in manifest.get("evidence", []):
        if item.get("evidence_id") in required and not item.get("videos"):
            raise RuntimeError("Required review videos are missing.")
        for video in item.get("videos", []):
            if not (directory / video["path"]).is_file():
                raise RuntimeError(f"Missing review video: {video['path']}")
    state["review_frozen"] = True
    atomic_write_json(Path(run_dir) / "run.json", state)


def next_feedback_id(runs_dir: str | Path) -> str:
    """Return the next free feedback ID by scanning all event directories, including interrupted events."""
    seen = set()
    maximum = -1
    for event in sorted(Path(runs_dir).glob("run_*/feedback_events/*")):
        if not event.is_dir() or event.name.startswith("."):
            continue
        identifier = _identifier(event.name, FEEDBACK_ID)
        if identifier in seen:
            raise ValueError(f"Duplicate feedback ID: {identifier}")
        seen.add(identifier)
        maximum = max(maximum, int(identifier.split("_")[1]))
        path = event / "feedback.json"
        if path.exists() and read_json_object(path).get("feedback_id") != identifier:
            raise ValueError(f"Feedback ID does not match event directory: {path}")
    return f"feedback_{maximum + 1:04d}"


def store_feedback_event(run_dir: Path, identifier: str, payload: dict, raw_text: str) -> Path:
    """Publish a complete event directory; a failed write does not consume the ID."""
    _identifier(identifier, FEEDBACK_ID)
    root = Path(run_dir) / "feedback_events"
    root.mkdir(parents=True, exist_ok=True)
    target = root / identifier
    temporary = Path(tempfile.mkdtemp(prefix=".feedback-", dir=root))
    try:
        from campaign.utils.artifacts import atomic_write_text
        atomic_write_text(temporary / "raw.md", raw_text)
        atomic_write_json(temporary / "feedback.json", payload)
        os.rename(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target
