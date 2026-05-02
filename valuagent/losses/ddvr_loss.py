from __future__ import annotations

import torch


def ddvr_price_contrastive(z_func: torch.Tensor, price: torch.Tensor, delta: float, margin: float) -> torch.Tensor:
    """Weak price supervision on functional subspace (paper Eq. L_price)."""
    b = z_func.shape[0]
    if b < 2:
        return z_func.new_tensor(0.0)
    # Pairwise within minibatch (scalable surrogate for full dataset mining).
    dp = (price.view(-1, 1) - price.view(1, -1)).abs()
    sim = (dp < float(delta)).float()
    dist = ((z_func.unsqueeze(1) - z_func.unsqueeze(0)) ** 2).sum(-1)
    eye = torch.eye(b, device=z_func.device, dtype=z_func.dtype)
    sim = sim * (1 - eye)
    dissim = (1 - sim) * (1 - eye)
    l_sim = (sim * dist).sum() / (sim.sum() + 1e-6)
    l_diss = (dissim * torch.relu(float(margin) - dist)).sum() / (dissim.sum() + 1e-6)
    return l_sim + l_diss


def ddvr_style_invariance(z_func: torch.Tensor, grade: torch.Tensor) -> torch.Tensor:
    """Fallback cosmetic invariance when true style pairs are unavailable (paper Sec. 3.1)."""
    loss = z_func.new_tensor(0.0)
    n = 0
    for g in torch.unique(grade):
        mask = grade == g
        idx = torch.where(mask)[0]
        if int(idx.numel()) < 2:
            continue
        i, j = idx[0], idx[1]
        loss = loss + ((z_func[i] - z_func[j]) ** 2).sum()
        n += 1
    return loss / max(n, 1)


def ddvr_reconstruction(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.mean((x_hat - x) ** 2)
