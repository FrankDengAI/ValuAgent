from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class LLMProbeResult:
    pred_grade: str
    pred_price: float
    raw: str


class MultimodalLLMProber(Protocol):
    name: str

    def grade_listing(self, *, images: list[np.ndarray], title: str, specs: str) -> LLMProbeResult: ...
