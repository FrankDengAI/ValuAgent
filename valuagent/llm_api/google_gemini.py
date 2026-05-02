from __future__ import annotations

import json
import os

from valuagent.llm_api.base import LLMProbeResult
from valuagent.llm_api.prompts import build_probe_prompt


class GeminiProber:
    name = "gemini-1.5-pro"

    def __init__(self, *, api_key: str | None = None, model: str = "models/gemini-1.5-pro") -> None:
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))
        self.model = model

    def grade_listing(self, *, images, title: str, specs: str) -> LLMProbeResult:
        _ = images
        if not self.api_key:
            raise RuntimeError("GOOGLE_API_KEY/GEMINI_API_KEY is empty.")

        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        mdl = genai.GenerativeModel(self.model)
        prompt = build_probe_prompt(text=title, specs=specs)
        resp = mdl.generate_content(prompt)
        raw = resp.text or ""
        try:
            obj = json.loads(raw)
            return LLMProbeResult(str(obj["grade"]), float(obj["price_yuan"]), raw)
        except Exception:
            return LLMProbeResult("A", float("nan"), raw)
