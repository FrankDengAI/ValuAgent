from __future__ import annotations

import torch


class AugmentedLagrangianDAG:
    """Dual ascent on NOTEARS constraint h(A)≈0 (paper Sec. 3.4 sketch)."""

    def __init__(self, rho: float, dual_lr: float) -> None:
        self.rho = float(rho)
        self.dual_lr = float(dual_lr)
        self.lam = torch.tensor(0.0)

    def penalty(self, h: torch.Tensor) -> torch.Tensor:
        """Augmented term: λh + 0.5ρ h^2 (scalar h)."""
        lam = self.lam.to(device=h.device, dtype=h.dtype)
        return lam * h + 0.5 * self.rho * (h**2)

    @torch.no_grad()
    def dual_update(self, h: torch.Tensor) -> None:
        self.lam = self.lam + self.dual_lr * h.detach().cpu()
