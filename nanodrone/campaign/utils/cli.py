"""Keep generated follow-up commands bound to the selected campaign."""

from pathlib import Path
import re
import shlex
from typing import Any


_ENTRY_POINT = re.compile(
    r"\bpython (?:-m campaign\.[A-Za-z_][\w.]*|(?:prepare|train|test)\.py)\b"
)


def bind_config_commands(payload: Any, config_path: str | Path) -> Any:
    """Insert a shell-quoted --config at each local campaign command.

    Commands already carrying an explicit configuration retain that argument.
    Recursion also covers lists of next commands and explanatory instructions.
    """
    if isinstance(payload, dict):
        return {key: bind_config_commands(value, config_path) for key, value in payload.items()}
    if isinstance(payload, list):
        return [bind_config_commands(value, config_path) for value in payload]
    if not isinstance(payload, str):
        return payload
    matches = list(_ENTRY_POINT.finditer(payload))
    for index in range(len(matches) - 1, -1, -1):
        match = matches[index]
        end = matches[index + 1].start() if index + 1 < len(matches) else len(payload)
        if re.search(r"--config(?:\s|=)", payload[match.end():end]):
            continue
        argument = " --config " + shlex.quote(str(Path(config_path).resolve()))
        payload = payload[:match.end()] + argument + payload[match.end():]
    return payload
