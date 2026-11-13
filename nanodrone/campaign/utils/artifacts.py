from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

CAMPAIGN_TIMEZONE = ZoneInfo("UTC")
TASK_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Atomic write helpers
# ---------------------------------------------------------------------------

def task_relative_text(text: str) -> str:
    """Write paths under the task root relative to it, so records are machine-independent."""
    return text.replace(str(TASK_ROOT) + os.sep, "")


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically replace a text file using a temporary sibling."""

    text = task_relative_text(text)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    return atomic_write_text(path, json.dumps(json_safe(payload), indent=2, allow_nan=False))


# ---------------------------------------------------------------------------
# Log and JSON helpers
# ---------------------------------------------------------------------------

def append_log_line(log_path: Path, line: str) -> None:
    """Append a line to a log file, creating parent directories."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def local_timestamp() -> str:
    return datetime.now(CAMPAIGN_TIMEZONE).replace(microsecond=0).isoformat()


def read_json_object(path: str | Path) -> dict[str, Any]:
    """Read a JSON file, requiring its top-level value to be an object."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def write_json_guarded(
    path: str | Path,
    payload: dict[str, Any],
    *,
    force: bool = False,
    message: str,
    idempotent: bool = False,
) -> None:
    """Write a JSON artifact, refusing to clobber an existing file unless force."""

    path = Path(path)
    if path.exists():
        if idempotent and read_json_object(path) == payload:
            return
        if not force:
            raise FileExistsError(message)
    atomic_write_json(path, payload)


# ---------------------------------------------------------------------------
# JSON serialization helpers
# ---------------------------------------------------------------------------

def json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and Paths into JSON-serializable Python values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value
