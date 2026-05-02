from __future__ import annotations

import torch
import torch.nn as nn


class DAGGuidedFusion(nn.Module):
    """Paper Eq.~(169--172): ``\\tilde{z}_m = z_m + \\sum_{m'\\in\\mathrm{Pa}(m)} a_{m'm}\\,\\mathrm{Attn}(z_m,z_{m'})``.

    We treat ``\\mathrm{Pa}(m)`` as all modalities ``m'\\neq m`` with learnable nonnegative weights
    ``a_{m'm}=A[m',m]`` (parent ``m'`` → child ``m``). Each parent contributes a *separate*
    multi-head cross-attention message scaled by ``a_{m'm}`` (no softmax renormalization across parents).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, A: torch.Tensor, *, parent_edge_floor: float = 0.0) -> torch.Tensor:
        """tokens: (B,M,d); A: (M,M) with A[p,c] = weight parent p → child c."""
        _b, m, _d = tokens.shape
        if parent_edge_floor > 0.0:
            A = A * (A >= float(parent_edge_floor)).to(dtype=A.dtype)

        out_list: list[torch.Tensor] = []
        for c in range(m):
            z_c = tokens[:, c, :]  # (B,d)
            delta = torch.zeros_like(z_c)
            for p in range(m):
                if p == c:
                    continue
                w = A[p, c]
                z_p = tokens[:, p, :]
                q = z_c.unsqueeze(1)
                k = z_p.unsqueeze(1)
                v = z_p.unsqueeze(1)
                msg, _ = self.mha(q, k, v, need_weights=False)
                delta = delta + w * msg.squeeze(1)
            z_tilde = z_c + self.dropout(delta)
            z_tilde = self.norm(z_tilde)
            out_list.append(z_tilde)
        return torch.stack(out_list, dim=1)
