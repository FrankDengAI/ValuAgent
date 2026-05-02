from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from valuagent.models.ddvr.ddvr_module import DDVRModule
from valuagent.models.ucgb.ucgb_module import UCGBModule
from valuagent.models.vcci.vcci_module import VCCIModule
from valuagent.schema import ListingBatch, ValuAgentOutput


class ValuAgentModel(nn.Module):
    """End-to-end ValuAgent: DDVR -> VCCI -> UCGB (paper Fig. 1)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        abl = cfg.model.get("ablation")
        self._ablation_no_ddvr = bool(abl.get("no_ddvr", False)) if abl is not None else False
        self._ablation_no_vcci = bool(abl.get("no_vcci", False)) if abl is not None else False
        self._ablation_no_ucgb = bool(abl.get("no_ucgb", False)) if abl is not None else False
        self.ddvr = DDVRModule(cfg)
        d_f = int(cfg.model.ddvr.d_f)
        d_c = int(cfg.model.ddvr.d_c)
        self._ddvr_merge = nn.Linear(d_f + d_c, d_f)
        self.vcci = VCCIModule(cfg)
        self.ucgb = UCGBModule(cfg)

    def _encode_visual_ablate_ddvr(self, batch: ListingBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if batch.images_multiview is not None:
            stack = batch.images_multiview
            b, n, c, h, w = stack.shape
            flat = stack.reshape(b * n, c, h, w)
            _, zf, zc = self.ddvr.encoder(flat)
            z_merged = self._ddvr_merge(torch.cat([zf, zc], dim=-1)).view(b, n, -1).mean(dim=1)
            z_cosm = torch.zeros_like(z_merged)
            ref = batch.images
        else:
            _, zf, zc = self.ddvr.encoder(batch.images)
            z_merged = self._ddvr_merge(torch.cat([zf, zc], dim=-1))
            z_cosm = torch.zeros_like(z_merged)
            ref = batch.images
        x_hat_v = F.interpolate(ref, size=(224, 224), mode="bilinear", align_corners=False)
        return z_merged, z_cosm, x_hat_v

    def forward(self, batch: ListingBatch, *, inference: bool = False) -> ValuAgentOutput:
        if self._ablation_no_ddvr:
            z_func, z_cosm, x_hat_v = self._encode_visual_ablate_ddvr(batch)
        elif batch.images_multiview is not None:
            z_func, z_cosm, x_hat_v = self.ddvr.forward_multiview(
                batch.images_multiview, primary_for_recon=batch.images
            )
        else:
            z_func, z_cosm, x_hat_v = self.ddvr(batch.images)
        z_func_style = None
        if batch.images_style is not None and not inference:
            if self._ablation_no_ddvr:
                _, zf_s, zc_s = self.ddvr.encoder(batch.images_style)
                z_func_style = self._ddvr_merge(torch.cat([zf_s, zc_s], dim=-1))
            else:
                z_func_style, _, _ = self.ddvr(batch.images_style)
        z_agg, A, A_masked, s_m, fused_tokens, _parts = self.vcci(
            z_func,
            batch.specs,
            batch.battery,
            batch.accessories,
            batch.text_input_ids,
            batch.text_attention_mask,
            inference=inference,
        )
        uc = self.ucgb(z_agg)
        if self._ablation_no_ucgb:
            b = z_agg.shape[0]
            z0 = uc["p_hat"].new_zeros(b)
            mid = 0.5 * (uc["v_lo"] + uc["v_hi"])
            uc = {**uc, "u_al": z0, "u_ep": z0, "v_lo": mid, "v_hi": mid}
        out: ValuAgentOutput = {
            "p_hat": uc["p_hat"],
            "alpha": uc["alpha"],
            "u_al": uc["u_al"],
            "u_ep": uc["u_ep"],
            "v_lo": uc["v_lo"],
            "v_hi": uc["v_hi"],
            "z_func": z_func,
            "z_func_style": z_func_style,
            "z_cosm": z_cosm,
            "x_hat_v": x_hat_v,
            "z_agg": z_agg,
            "A": A,
            "A_masked": A_masked,
            "s_m": s_m,
        }
        _ = fused_tokens  # reserved for saliency hooks / qualitative tooling
        return out

    def forward_cf_logits(self, batch: ListingBatch, modality_idx: int, *, inference: bool = False) -> Any:
        """Counterfactual distribution after ablating one modality token."""
        if self._ablation_no_ddvr:
            z_func, _, _ = self._encode_visual_ablate_ddvr(batch)
        else:
            z_func, _, _ = self.ddvr(batch.images)
        z_agg_cf, _ = self.vcci.forward_cf(
            z_func,
            batch.specs,
            batch.battery,
            batch.accessories,
            batch.text_input_ids,
            batch.text_attention_mask,
            mask_modality=int(modality_idx),
            inference=inference,
        )
        uc = self.ucgb(z_agg_cf)
        return uc["p_hat"]
