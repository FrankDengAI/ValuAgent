from __future__ import annotations

from pathlib import Path

import torch

import valuagent.models  # noqa: F401
from valuagent.data.dataset import SecondHandMobileDataset, collate_listing_batch
from valuagent.schema import ListingBatch
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.registry import build_model_from_cfg


def _to_device(batch: ListingBatch, device: torch.device) -> ListingBatch:
    return ListingBatch(
        images=batch.images.to(device),
        text_input_ids=batch.text_input_ids.to(device),
        text_attention_mask=batch.text_attention_mask.to(device),
        specs=batch.specs.to(device),
        battery=batch.battery.to(device),
        accessories=batch.accessories.to(device),
        price=batch.price.to(device) if batch.price is not None else None,
        grade=batch.grade.to(device),
        brand_id=batch.brand_id.to(device),
        images_multiview=batch.images_multiview.to(device) if batch.images_multiview is not None else None,
        images_style=batch.images_style.to(device) if batch.images_style is not None else None,
        listing_id=batch.listing_id,
    )


def test_valuagent_forward_cpu_smoke():
    root = Path(__file__).resolve().parents[1]
    cfg = merge_hydra_like_experiment(root / "configs" / "experiment" / "smoke.yaml")
    cfg.device = "cpu"
    model = build_model_from_cfg(cfg).eval()
    ds = SecondHandMobileDataset.from_config(cfg, split="train")
    batch = _to_device(collate_listing_batch([ds[0], ds[1]]), torch.device("cpu"))
    with torch.no_grad():
        out = model(batch, inference=True)
    assert out["p_hat"].shape[0] == 2
    assert out["alpha"].shape[-1] == int(cfg.model.num_classes)
