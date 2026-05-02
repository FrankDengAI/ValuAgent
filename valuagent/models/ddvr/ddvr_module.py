from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn

from valuagent.models.ddvr.decoder import DDVRDecoder
from valuagent.models.ddvr.encoder import DDVREncoder


class DDVRModule(nn.Module):
    """DDVR wrapper used by ValuAgent (encode + decode)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        m = cfg.model
        d = m.ddvr
        self.encoder = DDVREncoder(
            timm_variant=str(d.timm_variant),
            pretrained=bool(d.pretrained),
            d_v=int(d.d_v),
            d_f=int(d.d_f),
            d_c=int(d.d_c),
        )
        z_dim = int(d.d_f) + int(d.d_c)
        chans = list(d.decoder_channels)
        self.decoder = DDVRDecoder(z_dim=z_dim, channels=chans)

    def forward(self, images):
        _, z_func, z_cosm = self.encoder(images)
        z_cat = torch.cat([z_func, z_cosm], dim=-1)
        x_hat = self.decoder(z_cat)
        return z_func, z_cosm, x_hat

    def forward_multiview(self, stack: torch.Tensor, *, primary_for_recon: torch.Tensor | None = None):
        """Up to six appearance crops (Sec.~4): mean-pool functional/cosmetic tokens; recon from primary view."""
        b, n, c, h, w = stack.shape
        flat = stack.reshape(b * n, c, h, w)
        _, zf, zc = self.encoder(flat)
        d = zf.shape[-1]
        z_func = zf.reshape(b, n, d).mean(dim=1)
        z_cosm = zc.reshape(b, n, d).mean(dim=1)
        ref = primary_for_recon if primary_for_recon is not None else stack[:, 0]
        _, zf_r, zc_r = self.encoder(ref)
        x_hat = self.decoder(torch.cat([zf_r, zc_r], dim=-1))
        return z_func, z_cosm, x_hat
