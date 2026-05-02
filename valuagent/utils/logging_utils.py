from __future__ import annotations

import logging
import sys
from typing import Any

from rich.logging import RichHandler


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging with Rich formatting (stdout)."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=False, show_path=False)],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_kv(logger: logging.Logger, prefix: str, kv: dict[str, Any]) -> None:
    """Structured one-line key/value log."""
    parts = [f"{k}={v}" for k, v in kv.items()]
    logger.info("%s | %s", prefix, " ".join(parts))
