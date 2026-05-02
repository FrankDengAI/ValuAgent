from __future__ import annotations

from pathlib import Path

import valuagent.models  # noqa: F401
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.registry import build_model_from_cfg


def test_build_b1():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "baseline" / "b1_vit_image.yaml")
    m = build_model_from_cfg(cfg)
    assert m.__class__.__name__ == "B1ViTImage"
