from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# YAML writer
# ---------------------------------------------------------------------------

def _dump_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _dump_lines(value: Any, indent: int = 0) -> list[str]:
    prefix = " " * indent
    if isinstance(value, dict):
        if not value:
            return [prefix + "{}"]
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{prefix}{key}:")
                lines.extend(_dump_lines(item, indent + 2))
            elif isinstance(item, dict):
                lines.append(f"{prefix}{key}: {{}}")
            elif isinstance(item, list):
                lines.append(f"{prefix}{key}: []")
            else:
                lines.append(f"{prefix}{key}: {_dump_scalar(item)}")
        return lines
    if isinstance(value, list):
        if not value:
            return [prefix + "[]"]
        lines = []
        for item in value:
            if isinstance(item, dict):
                if not item:
                    lines.append(prefix + "- {}")
                    continue
                first = True
                for key, child in item.items():
                    if first:
                        if isinstance(child, (dict, list)) and child:
                            lines.append(f"{prefix}- {key}:")
                            lines.extend(_dump_lines(child, indent + 4))
                        elif isinstance(child, dict):
                            lines.append(f"{prefix}- {key}: {{}}")
                        elif isinstance(child, list):
                            lines.append(f"{prefix}- {key}: []")
                        else:
                            lines.append(f"{prefix}- {key}: {_dump_scalar(child)}")
                        first = False
                    else:
                        child_prefix = " " * (indent + 2)
                        if isinstance(child, (dict, list)) and child:
                            lines.append(f"{child_prefix}{key}:")
                            lines.extend(_dump_lines(child, indent + 4))
                        elif isinstance(child, dict):
                            lines.append(f"{child_prefix}{key}: {{}}")
                        elif isinstance(child, list):
                            lines.append(f"{child_prefix}{key}: []")
                        else:
                            lines.append(f"{child_prefix}{key}: {_dump_scalar(child)}")
            elif isinstance(item, list):
                lines.append(prefix + "-")
                lines.extend(_dump_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_dump_scalar(item)}")
        return lines
    return [prefix + _dump_scalar(value)]


def dump_minimal_yaml(payload: dict[str, Any]) -> str:
    """Serialize a restricted YAML subset that load_minimal_yaml round-trips exactly."""
    return "\n".join(_dump_lines(payload)) + "\n"


# ---------------------------------------------------------------------------
# YAML reader
# ---------------------------------------------------------------------------

def load_minimal_yaml(path: str | Path) -> dict[str, Any]:
    """Parse a YAML file into a dict, requiring a mapping (or empty document) at the top level."""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse YAML content in {path}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Top-level YAML content in {path} must be a mapping.")
    return payload
