from __future__ import annotations

from dataclasses import dataclass

import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from valuagent.metrics.attribution import summarize_modality_mass
from valuagent.metrics.calibration import expected_calibration_error
from valuagent.metrics.consistency import evaluative_consistency
from valuagent.metrics.grading import acc1, boundary_acc1
from valuagent.metrics.pricing import price_mae_by_brand_clip
from valuagent.schema import ListingBatch


@dataclass(slots=True)
class EvalMetrics:
    acc1: float
    bnd_acc1: float
    mae: float
    ece: float
    consistency: float
    modality_mass_mean: list[float] | None


class Evaluator:
    """Paper Table 1 / Table 2 style evaluation."""

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device

    @torch.no_grad()
    def evaluate(self, model: nn.Module, loader: DataLoader, *, passes: int = 1) -> EvalMetrics:
        model.eval()
        preds: list[torch.Tensor] = []
        probs: list[torch.Tensor] = []
        confs: list[torch.Tensor] = []
        grades: list[torch.Tensor] = []
        prices: list[torch.Tensor] = []
        brands: list[torch.Tensor] = []
        masses: list[torch.Tensor] = []
        price_hat: list[torch.Tensor] = []

        for batch in tqdm(loader, desc="eval", leave=False):
            b = self._to_device(batch)
            out = model(b, inference=True)
            if "logits" in out:
                logits = out["logits"]
                pr = torch.softmax(logits, dim=-1)
                pred = logits.argmax(dim=-1)
                conf = pr.max(dim=-1).values
            else:
                pr = out["p_hat"]
                pred = pr.argmax(dim=-1)
                conf = pr.max(dim=-1).values
            preds.append(pred.detach().cpu())
            probs.append(pr.detach().cpu())
            confs.append(conf.detach().cpu())
            grades.append(b.grade.detach().cpu())
            if b.price is not None:
                prices.append(b.price.detach().cpu())
                if "v_lo" in out and "v_hi" in out:
                    mid = (out["v_lo"] + out["v_hi"]) * 0.5
                else:
                    proxy = torch.tensor([6500.0, 5200.0, 3500.0, 1800.0], device=b.images.device)
                    mid = pr @ proxy
                price_hat.append(mid.detach().cpu())
            brands.append(b.brand_id.detach().cpu())
            if "s_m" in out and out["s_m"] is not None:
                masses.append(out["s_m"].detach().cpu())

        y_hat = torch.cat(preds)
        y = torch.cat(grades)
        pr = torch.cat(probs)
        conf = torch.cat(confs)

        a1 = acc1(y_hat, y)
        ba = boundary_acc1(y_hat, y)
        ece = expected_calibration_error(conf.numpy(), y_hat.numpy(), y.numpy(), n_bins=15)

        if prices:
            price_pred = torch.cat(price_hat).numpy()
            mae = price_mae_by_brand_clip(
                y_price=torch.cat(prices).numpy(),
                y_hat_price=price_pred,
                brand=torch.cat(brands).numpy(),
            )
        else:
            mae = float("nan")

        # Consistency: repeat passes with dropout on if model has train mode toggles - simplified here.
        cons = evaluative_consistency(model, loader, self.device, n_passes=passes)

        mm = None
        if masses:
            mm = summarize_modality_mass(torch.cat(masses, dim=0))

        return EvalMetrics(
            acc1=float(a1),
            bnd_acc1=float(ba),
            mae=float(mae),
            ece=float(ece),
            consistency=float(cons),
            modality_mass_mean=mm,
        )

    def _to_device(self, batch: ListingBatch) -> ListingBatch:
        return ListingBatch(
            images=batch.images.to(self.device, non_blocking=True),
            text_input_ids=batch.text_input_ids.to(self.device, non_blocking=True),
            text_attention_mask=batch.text_attention_mask.to(self.device, non_blocking=True),
            specs=batch.specs.to(self.device, non_blocking=True),
            battery=batch.battery.to(self.device, non_blocking=True),
            accessories=batch.accessories.to(self.device, non_blocking=True),
            price=batch.price.to(self.device, non_blocking=True) if batch.price is not None else None,
            grade=batch.grade.to(self.device, non_blocking=True),
            brand_id=batch.brand_id.to(self.device, non_blocking=True),
            images_multiview=batch.images_multiview.to(self.device, non_blocking=True)
            if batch.images_multiview is not None
            else None,
            images_style=batch.images_style.to(self.device, non_blocking=True)
            if batch.images_style is not None
            else None,
            listing_id=batch.listing_id,
        )
