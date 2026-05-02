from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from valuagent.schema import ListingBatch


@torch.no_grad()
def evaluative_consistency(model: nn.Module, loader: DataLoader, device: torch.device, n_passes: int = 5) -> float:
    """Majority-agreement rate across repeated forward passes (paper Sec. 4)."""
    if n_passes <= 1:
        return 1.0
    was_training = model.training
    preds: list[torch.Tensor] = []
    try:
        model.train()  # dropout ON (where present)
        for batch in loader:
            b = _to_dev(batch, device)
            votes = []
            for _ in range(n_passes):
                out = model(b, inference=False)
                if "logits" in out:
                    votes.append(out["logits"].argmax(-1))
                else:
                    votes.append(out["p_hat"].argmax(-1))
            stacked = torch.stack(votes, dim=1)  # (B,P)
            mode, _ = torch.mode(stacked, dim=1)
            agree = (stacked == mode.unsqueeze(1)).float().mean(dim=1)
            preds.append(agree)
    finally:
        model.train(was_training)
    return float(torch.cat(preds).mean().item()) if preds else 1.0


def _to_dev(batch: ListingBatch, device: torch.device) -> ListingBatch:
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
