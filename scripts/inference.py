from __future__ import annotations

import argparse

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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, default="")
    args = p.parse_args()
    cfg = merge_hydra_like_experiment(args.config)
    device = torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg).to(device).eval()
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(payload["model"], strict=False)

    ds = SecondHandMobileDataset.from_config(cfg, split="test")
    batch = _to_device(collate_listing_batch([ds[0]]), device)
    with torch.no_grad():
        out = model(batch, inference=True)
    printable = {}
    for k, v in out.items():
        if hasattr(v, "detach"):
            printable[k] = v.detach().cpu().numpy().tolist()
        else:
            printable[k] = v
    print(printable)


if __name__ == "__main__":
    main()
