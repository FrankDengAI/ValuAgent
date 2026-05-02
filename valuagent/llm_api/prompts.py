from __future__ import annotations

FEW_SHOT_COT_GRADING_PROMPT = """You are an expert second-hand mobile grader.
Return STRICT JSON with keys: grade in {{S,A,B,C}}, price_yuan (number), chain_of_thought (string).

5-shot exemplars:
1) cracked screen + normal text -> {{"grade":"B","price_yuan":2100,"chain_of_thought":"functional damage dominates"}}
2) mint photos + flagship specs -> {{"grade":"S","price_yuan":6400,"chain_of_thought":"cosmetics excellent"}}
3) heavy scratches, battery 0.62 -> {{"grade":"C","price_yuan":1200,"chain_of_thought":"wear + low battery"}}
4) seller exaggerates but images show mild wear -> {{"grade":"A","price_yuan":4300,"chain_of_thought":"trust vision over hype"}}
5) water exposure hints + corrosion -> {{"grade":"C","price_yuan":900,"chain_of_thought":"tail risk"}}

Now grade this listing:
Title+description: {text}
Structured summary: {specs}
"""


def build_probe_prompt(*, text: str, specs: str) -> str:
    return FEW_SHOT_COT_GRADING_PROMPT.format(text=text, specs=specs)
