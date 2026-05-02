"""Write small deterministic ``.pt`` placeholders under ``artifacts/weights/dummy/`` for layout tests."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DUMMY = ROOT / "artifacts" / "weights" / "dummy"


def main() -> None:
    DUMMY.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(42)
    torch.save({"W": torch.randn(64, 64, generator=g)}, DUMMY / "ddvr_stub.pt")
    torch.save({"A_logits": torch.randn(3, 3, generator=g) * 0.02}, DUMMY / "vcci_dag_stub.pt")
    torch.save({"alpha_head": torch.randn(4, 64, generator=g)}, DUMMY / "ucgb_head_stub.pt")
    torch.save(
        {
            "model": {
                "ddvr.encoder.backbone.model.cls_token": torch.randn(1, 1, 192, generator=g),
                "vcci.dag.logits": torch.randn(3, 3, generator=g) * 0.02,
            },
            "epoch": 0,
            "extra": {"note": "placeholder, not trained"},
        },
        DUMMY / "full_checkpoint_stub.pt",
    )
    torch.save(
        {
            "tabular_mlp": torch.randn(32, 25, generator=g) * 0.01,
            "text_proj": torch.randn(64, 768, generator=g) * 0.01,
        },
        DUMMY / "encoders_stub.pt",
    )
    ckpt_dir = ROOT / "artifacts" / "checkpoints" / "dummy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": {"stub": torch.ones(2, 2)}, "optimizer": None, "epoch": 0, "extra": {}},
        ckpt_dir / "epoch0000.pt",
    )
    (ckpt_dir / "index.json").write_text('{"checkpoints": []}', encoding="utf-8")
    print("Wrote:", DUMMY, ckpt_dir)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
