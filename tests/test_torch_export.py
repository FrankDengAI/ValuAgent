from __future__ import annotations

from pathlib import Path

import torch

import valuagent.models  # noqa: F401
from valuagent.io.torch_export import load_serving_bundle, save_serving_bundle
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.registry import build_model_from_cfg


def test_save_load_serving_bundle_roundtrip(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    cfg.device = "cpu"
    model = build_model_from_cfg(cfg).eval()
    p = tmp_path / "bundle.pt"
    save_serving_bundle(model, p, meta={"k": "v"})
    loaded = load_serving_bundle(p, map_location="cpu")
    assert "state_dict" in loaded and "meta" in loaded
    assert loaded["meta"]["k"] == "v"
