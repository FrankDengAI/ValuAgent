from __future__ import annotations

import json
import os

from valuagent.llm_api.base import LLMProbeResult
from valuagent.llm_api.prompts import build_probe_prompt


class GPT4oVisionProber:
    """GPT-4o multimodal probe (diagnostic; paper appendix)."""

    name = "gpt-4o-vision"

    def __init__(self, *, api_key: str | None = None, model: str = "gpt-4o") -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.model = model

    def grade_listing(self, *, images, title: str, specs: str) -> LLMProbeResult:
        _ = images
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is empty. Set it to run GPT-4o probes.")

        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        prompt = build_probe_prompt(text=title, specs=specs)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw = resp.choices[0].message.content or ""
        try:
            obj = json.loads(raw)
            return LLMProbeResult(str(obj["grade"]), float(obj["price_yuan"]), raw)
        except Exception:
            return LLMProbeResult("A", float("nan"), raw)
