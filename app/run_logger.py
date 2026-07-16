from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_LOG_PATH = Path("logs/agent_runs.jsonl")


def get_log_path(
    log_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve the Agent JSONL log path."""
    if log_path is not None:
        return Path(log_path)

    configured_path = os.getenv("AGENT_LOG_PATH")

    if configured_path:
        return Path(configured_path)

    return DEFAULT_LOG_PATH


def write_run_log(
    record: dict[str, Any],
    log_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Append one Agent run record as a JSON line."""
    path = get_log_path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(record)
    payload.setdefault(
        "logged_at",
        datetime.now(timezone.utc).isoformat(),
    )

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(
                payload,
                ensure_ascii=False,
                default=str,
            )
        )
        file.write("\n")

    return path


def load_run_logs(
    log_path: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Load all Agent run records from a JSONL log file."""
    path = get_log_path(log_path)

    if not path.exists():
        return []

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped_line = line.strip()

            if not stripped_line:
                continue

            try:
                record = json.loads(stripped_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of '{path}'."
                ) from error

            records.append(record)

    return records
