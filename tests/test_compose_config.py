from __future__ import annotations

from pathlib import Path

from valuagent.utils.compose_config import merge_hydra_like_experiment


def test_merge_smoke_experiment():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    assert cfg.model.name == "valuagent"
    assert int(cfg.data.train_samples) == 64
