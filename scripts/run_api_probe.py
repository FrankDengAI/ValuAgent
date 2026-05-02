from __future__ import annotations

"""Appendix-style API probes (requires keys + network)."""

from valuagent.llm_api.api_evaluator import APIProbeEvaluator


def main() -> None:
    # Example wiring; users plug real rows.
    rows = [{"title": "t", "specs": "s", "grade": 1, "price": 2000.0, "images": []}]
    try:
        from valuagent.llm_api.openai_gpt4o import GPT4oVisionProber

        ev = APIProbeEvaluator(GPT4oVisionProber())
        print(ev.evaluate_slice(rows))
    except Exception as e:
        print("API probe skipped:", e)


if __name__ == "__main__":
    main()
