from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


class NullLogger:
    def log(self, step: int, payload: dict[str, Any]) -> None:
        return None


class JsonlTrainingLogger:
    """Append-only JSONL log under ``paths.logs_dir`` for audit trails."""

    def __init__(self, log_dir: Path, filename: str = "events.jsonl") -> None:
        self.path = Path(log_dir) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, payload: dict[str, Any]) -> None:
        row = {"step": int(step)}
        for k, v in payload.items():
            if is_dataclass(v):
                row[k] = asdict(v)
            elif hasattr(v, "__dict__") and not isinstance(v, (int, float, str, bool, type(None))):
                row[k] = str(v)
            else:
                row[k] = v
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
