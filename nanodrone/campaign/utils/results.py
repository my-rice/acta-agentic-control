from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any


from campaign.utils.artifacts import atomic_write_text
from campaign.utils.paths import stored_path


RESULTS_HEADER = [
    "iteration", "commit", "goal_version", "incumbent_run",
    "guardrail_status", "human_decision", "feedback_id",
    "val_benchmark_score", "val_mean_cost", "description",
]


# ---------------------------------------------------------------------------
# Results and journal helpers
# ---------------------------------------------------------------------------

def append_results_row(results_path: str | Path, row: dict[str, Any]) -> None:
    """Append one row to the results.tsv ledger rejecting conflicting rewrites."""
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    missing = [key for key in RESULTS_HEADER if key not in row]
    if missing:
        raise ValueError(f"Results row is missing keys: {missing}")
    if results_path.exists() and results_path.stat().st_size:
        with results_path.open("r", encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle, delimiter="\t"))
        key = str(row["iteration"])
        matches = [item for item in existing if str(item.get("iteration")) == key]
        normalized = {field: str(row[field]) for field in RESULTS_HEADER}
        if matches:
            if any(all(str(item.get(field, "")) == normalized[field] for field in RESULTS_HEADER) for item in matches):
                return
            raise ValueError(f"Results already contain a different row for iteration {key}.")
    existing_text = results_path.read_text(encoding="utf-8") if results_path.exists() else ""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=RESULTS_HEADER, delimiter="\t", lineterminator="\n")
    if not existing_text:
        writer.writeheader()
    writer.writerow({key: row[key] for key in RESULTS_HEADER})
    atomic_write_text(results_path, existing_text + buffer.getvalue())


def append_journal_entry(search_journal_path: str | Path, text: str, *, event_id: str | None = None) -> None:
    """Append a narrative entry to the search journal, skipping duplicates tagged with the same event_id."""
    search_journal_path = Path(search_journal_path)
    search_journal_path.parent.mkdir(parents=True, exist_ok=True)
    marker = None if event_id is None else f"<!-- event:{event_id} -->"
    if marker is not None and search_journal_path.exists() and marker in search_journal_path.read_text(encoding="utf-8"):
        return
    existing = search_journal_path.read_text(encoding="utf-8") if search_journal_path.exists() else ""
    addition = ("\n\n" if existing else "") + ((marker + "\n") if marker is not None else "") + text.rstrip() + "\n"
    atomic_write_text(search_journal_path, existing + addition)


def journal_path(path: str | Path, *, base_dir: str | Path) -> str:
    """Return a repo-relative POSIX path for journal references, falling back to the raw path."""
    path = Path(path)
    base_dir = Path(base_dir)
    try:
        return stored_path(path).resolve().relative_to(base_dir.resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


# ---------------------------------------------------------------------------
# Preference event helpers
# ---------------------------------------------------------------------------

def append_preference_extension_event(extensions_path: str | Path, payload: dict[str, Any]) -> None:
    """Append an approved-extension event to the extensions ledger, avoids duplicate entries for the same extension_id."""
    extensions_path = Path(extensions_path)
    extensions_path.parent.mkdir(parents=True, exist_ok=True)
    extension_id = str(payload.get("extension_id", ""))
    if extension_id and extensions_path.exists():
        for line in extensions_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            if str(existing.get("extension_id", "")) != extension_id:
                continue
            if existing == payload:
                return
            raise ValueError(f"Preference extension ID {extension_id} already exists with different content.")
    existing_text = extensions_path.read_text(encoding="utf-8") if extensions_path.exists() else ""
    atomic_write_text(extensions_path, existing_text + json.dumps(payload, allow_nan=False) + "\n")
