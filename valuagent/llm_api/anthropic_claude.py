from __future__ import annotations

import json
import os

from valuagent.llm_api.base import LLMProbeResult
from valuagent.llm_api.prompts import build_probe_prompt


class ClaudeProber:
    name = "claude-3-5-sonnet"

    def __init__(self, *, api_key: str | None = None, model: str = "claude-3-5-sonnet-20241022") -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model

    def grade_listing(self, *, images, title: str, specs: str) -> LLMProbeResult:
        _ = images
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is empty.")

        import anthropic

        client = anthropic.Anthropic(api_key=self.api_key)
        prompt = build_probe_prompt(text=title, specs=specs)
        msg = client.messages.create(
            model=self.model,
            max_tokens=512,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = "".join([b.text for b in msg.content if getattr(b, "text", None)])
        try:
            obj = json.loads(raw)
            return LLMProbeResult(str(obj["grade"]), float(obj["price_yuan"]), raw)
        except Exception:
            return LLMProbeResult("A", float("nan"), raw)
