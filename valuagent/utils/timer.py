from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class Timer:
    """Lightweight wall-clock timer for training steps."""

    total: float = 0.0
    n: int = 0
    _t0: float = field(default=0.0, repr=False)

    def tick(self) -> float:
        """Return elapsed seconds since last tick/reset and accumulate."""
        now = time.perf_counter()
        dt = now - self._t0
        self._t0 = now
        self.total += dt
        self.n += 1
        return dt

    def reset(self) -> None:
        self._t0 = time.perf_counter()
        self.total = 0.0
        self.n = 0

    @property
    def mean(self) -> float:
        return self.total / max(self.n, 1)

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _ = name  # reserved for structured logging hooks
            self.total += time.perf_counter() - t0
            self.n += 1
