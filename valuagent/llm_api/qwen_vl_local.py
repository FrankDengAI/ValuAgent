from __future__ import annotations

import json
import os

from valuagent.llm_api.base import LLMProbeResult
from valuagent.llm_api.prompts import build_probe_prompt


class Qwen25VLLocalProber:
    """Local Qwen2.5-VL probe (optional 4-bit; paper appendix)."""

    name = "qwen2.5-vl-7b-instruct-4bit"

    def __init__(self, *, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct") -> None:
        self.model_id = model_id

    def grade_listing(self, *, images, title: str, specs: str) -> LLMProbeResult:
        _ = images
        prompt = build_probe_prompt(text=title, specs=specs)
        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as e:  # pragma: no cover
            raise ImportError("transformers required for local VL probe") from e

        device = "cuda" if os.getenv("VALUAGENT_FORCE_CPU", "") == "" else "cpu"
        processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(
            self.model_id,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        inputs = processor(text=prompt, return_tensors="pt").to(model.device if hasattr(model, "device") else "cpu")
        out = model.generate(**inputs, max_new_tokens=256)
        raw = processor.batch_decode(out, skip_special_tokens=True)[0]
        try:
            obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            return LLMProbeResult(str(obj["grade"]), float(obj["price_yuan"]), raw)
        except Exception:
            return LLMProbeResult("A", float("nan"), raw)
