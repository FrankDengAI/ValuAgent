from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

import valuagent.models  # noqa: F401
from valuagent.data.dataset import SecondHandMobileDataset, collate_listing_batch
from valuagent.schema import ListingBatch
from valuagent.losses.total_loss import TotalLoss
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.registry import build_model_from_cfg


def _batch(cfg) -> ListingBatch:
    ds = SecondHandMobileDataset.from_config(cfg, split="train")
    return collate_listing_batch([ds[0], ds[1]])


def test_ablation_no_ucgb_collapses_interval_and_zeros_u():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(["model.ablation.no_ucgb=true"]))
    cfg.device = "cpu"
    model = build_model_from_cfg(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = model(batch, inference=True)
    assert torch.allclose(out["u_al"], torch.zeros_like(out["u_al"]))
    assert torch.allclose(out["u_ep"], torch.zeros_like(out["u_ep"]))
    assert torch.allclose(out["v_lo"], out["v_hi"])


def test_ablation_no_ddvr_runs_on_cpu():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(["model.ablation.no_ddvr=true"]))
    cfg.device = "cpu"
    model = build_model_from_cfg(cfg).eval()
    batch = _batch(cfg)
    with torch.no_grad():
        out = model(batch, inference=True)
    assert out["p_hat"].shape == (2, int(cfg.model.num_classes))
    assert out["x_hat_v"].shape[-2:] == (224, 224)


def test_total_loss_ablation_no_vcci_zeros_dag_term():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(["model.ablation.no_vcci=true"]))
    cfg.device = "cpu"
    model = build_model_from_cfg(cfg).train()
    batch = _batch(cfg)
    out = model(batch, inference=False)
    lb = TotalLoss(cfg)(model, batch, out, epoch=0, device=torch.device("cpu"))
    assert lb.dag_h.item() == 0.0
