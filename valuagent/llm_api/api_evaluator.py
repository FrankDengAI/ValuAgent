from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from valuagent.llm_api.base import LLMProbeResult, MultimodalLLMProber


@dataclass(slots=True)
class APIProbeMetrics:
    acc1: float
    bnd: float
    mae: float
    ece: float


class APIProbeEvaluator:
    """500-listing stratified diagnostic slice (paper appendix; not a main-table baseline)."""

    def __init__(self, prober: MultimodalLLMProber) -> None:
        self.prober = prober

    def evaluate_slice(self, rows: list[dict]) -> APIProbeMetrics:
        preds = []
        grades = []
        prices = []
        confs = []
        for r in rows:
            res: LLMProbeResult = self.prober.grade_listing(
                images=r.get("images", []),
                title=str(r.get("title", "")),
                specs=str(r.get("specs", "")),
            )
            preds.append({"S": 0, "A": 1, "B": 2, "C": 3}.get(res.pred_grade.upper(), 1))
            grades.append(int(r["grade"]))
            prices.append(float(r.get("price", float("nan"))))
            confs.append(0.75)
        acc = float(np.mean(np.array(preds) == np.array(grades)))
        bnd_mask = np.isin(grades, [1, 2])
        bnd = float(np.mean(np.array(preds)[bnd_mask] == np.array(grades)[bnd_mask])) if bnd_mask.any() else float("nan")
        pred_prices = [float("nan")] * len(prices)
        mae = float(np.nanmean(np.abs(np.array(prices) - np.array(pred_prices))))
        ece = float(abs(acc - float(np.mean(confs))))
        return APIProbeMetrics(acc1=acc, bnd=bnd, mae=mae, ece=ece)
