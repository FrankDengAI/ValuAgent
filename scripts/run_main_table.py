from __future__ import annotations

"""Sweep B1–B10 + ValuAgent and print a LaTeX-friendly table (paper Table 1 style)."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    names = [
        ("b1", "vit_image"),
        ("b2", "bert_text"),
        ("b3", "mlp_spec"),
        ("b4", "concat_fusion"),
        ("b5", "cross_attn"),
        ("b6", "vilbert"),
        ("b7", "clip_ft"),
        ("b8", "blip2"),
        ("b9", "pipeline"),
        ("b10", "ordinalnet"),
    ]
    cfgs = [root / "configs" / "baseline" / f"{a}_{b}.yaml" for a, b in names] + [
        root / "configs" / "experiment" / "smoke.yaml"
    ]
    print("method,acc1,bnd,mae,ece,consistency")
    for c in cfgs:
        cmd = [sys.executable, str(root / "scripts" / "evaluate.py"), "--config", str(c)]
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
