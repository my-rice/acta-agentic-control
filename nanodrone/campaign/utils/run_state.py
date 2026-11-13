from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from campaign.utils.artifacts import atomic_write_json, local_timestamp

RUN_ID_RE = re.compile(r"^run_(\d{3,})$")


# ---------------------------------------------------------------------------
# Run ID helpers
# ---------------------------------------------------------------------------

def format_run_id(index: int) -> str:
    """Format a non-negative run index as a run_NNN identifier."""
    index = int(index)
    return f"run_{index:03d}"


def parse_run_id(run_id: str) -> int:
    """Parse a run_NNN identifier to its integer index."""
    match = RUN_ID_RE.fullmatch(str(run_id))
    if match is None:
        raise ValueError(f"Invalid run_id {run_id!r}.")
    return int(match.group(1))


def next_run_id(runs_dir: str | Path) -> str:
    """Return the next unused run_NNN id in a runs directory (run_000 when empty)."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return format_run_id(0)
    indices = []
    for child in runs_dir.iterdir():
        if child.is_dir():
            try:
                indices.append(parse_run_id(child.name))
            except ValueError:
                continue
    return format_run_id(max(indices) + 1 if indices else 0)


def iter_run_dirs(runs_dir: str | Path) -> list[Path]:
    """Return the existing run_NNN subdirectories, sorted by run index."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []
    out = []
    for child in runs_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            parse_run_id(child.name)
        except ValueError:
            continue
        out.append(child)
    return sorted(out, key=lambda path: parse_run_id(path.name))


# ---------------------------------------------------------------------------
# Run state helpers
# ---------------------------------------------------------------------------

def append_run_status(
    run_json_path: Path,
    state: dict[str, Any],
    status: str,
    updates: dict[str, Any] | None = None,
    *,
    dedup: bool = True,
    allow_overwrite: bool = True,
) -> dict[str, Any]:
    """Append a timestamped status transition to a run's state, persist it, and return the new state."""
    now = local_timestamp()
    next_state = dict(state)
    if updates:
        next_state.update(updates)
    next_state["status"] = status
    next_state["updated_at"] = now
    history = list(next_state.get("status_history", []))
    if not dedup or not history or history[-1].get("status") != status:
        history.append({"status": status, "at": now})
    next_state["status_history"] = history
    write_run_state(run_json_path, next_state, allow_overwrite=allow_overwrite)
    return next_state


def read_run_state(path: str | Path) -> dict[str, Any]:
    """Read a run.json state file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Run state must be a JSON object.")
    return payload


def write_run_state(
    path: str | Path,
    payload: dict[str, Any],
    *,
    allow_overwrite: bool = False,
) -> None:
    """Atomically write run state, refusing to overwrite an existing file unless allow_overwrite."""
    path = Path(path)
    if path.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite immutable run state {path}.")
    atomic_write_json(path, payload)
