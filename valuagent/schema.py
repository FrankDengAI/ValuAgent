from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

import torch
from torch import Tensor


@dataclass(slots=True)
class ListingBatch:
    """Batched listing tensors aligned with the paper's notation."""

    images: Tensor  # (B, 3, H, W) primary view (paper: appearance image x_v)
    text_input_ids: Tensor  # (B, L)
    text_attention_mask: Tensor  # (B, L)
    specs: Tensor  # (B, 25) hardware vector x_s
    battery: Tensor  # (B, 1) scalar b in [0,1]
    accessories: Tensor  # (B, A) binary flags x_a
    price: Tensor | None  # (B,) logged transaction price v (optional for inference)
    grade: Tensor  # (B,) integer labels 0..K-1 for {S,A,B,C}
    brand_id: Tensor  # (B,) for MAE clipping by brand
    images_multiview: Tensor | None = None  # (B,N,3,H,W), N<=6 primary appearance stack (Sec.~4)
    images_style: Tensor | None = None  # (B,3,H,W) cosmetic-only view for Sec. 3.1 L_style
    listing_id: list[str] | None = None


class ValuAgentOutput(TypedDict, total=False):
    """Typed forward outputs for auditing / logging."""

    p_hat: Tensor  # (B, K) expected grade probabilities
    alpha: Tensor  # (B, K) Dirichlet concentrations
    u_al: Tensor  # (B,) aleatoric uncertainty
    u_ep: Tensor  # (B,) epistemic uncertainty
    v_lo: Tensor  # (B,) price interval lower
    v_hi: Tensor  # (B,) price interval upper
    z_func: Tensor  # (B, d_f)
    z_func_style: Tensor | None  # functional embedding of images_style (optional)
    z_cosm: Tensor  # (B, d_c)
    x_hat_v: Tensor  # (B, 3, H, W) reconstruction
    z_agg: Tensor  # (B, d) fused representation
    A: Tensor  # (M, M) learned adjacency (pre-mask)
    A_masked: Tensor  # (M, M) masked at inference
    s_m: Tensor  # (M,) normalized outgoing mass per modality
    logits_cf: dict[str, Tensor]  # counterfactual logits per modality key


def detach_tree(x: Any) -> Any:
    """Detach nested structure for metric accumulation."""
    if torch.is_tensor(x):
        return x.detach()
    if isinstance(x, dict):
        return {k: detach_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(detach_tree(v) for v in x)
    return x
