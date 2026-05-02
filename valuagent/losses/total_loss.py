from __future__ import annotations

from dataclasses import dataclass

import torch
from omegaconf import DictConfig

from valuagent.losses.counterfactual import counterfactual_kl_hinge
from valuagent.losses.ddvr_loss import ddvr_price_contrastive, ddvr_reconstruction, ddvr_style_invariance
from valuagent.losses.evidential import edl_classification_loss
from valuagent.losses.notears import dag_penalty
from valuagent.losses.ordinal import ordinal_price_loss
from valuagent.models.valuagent import ValuAgentModel
from valuagent.schema import ListingBatch


@dataclass(slots=True)
class LossBreakdown:
    total: torch.Tensor
    edl_nll: torch.Tensor
    edl_kl: torch.Tensor
    ddvr: torch.Tensor
    cf: torch.Tensor
    ord: torch.Tensor
    dag_h: torch.Tensor


class TotalLoss(torch.nn.Module):
    """Implements Eq. (7) in the paper (without augmented Lagrangian dual state here)."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        model: ValuAgentModel,
        batch: ListingBatch,
        out: dict,
        *,
        epoch: int,
        device: torch.device,
    ) -> LossBreakdown:
        m = self.cfg.model
        lcfg = m.loss
        targets = batch.grade

        nll, kl = edl_classification_loss(
            out["alpha"],
            targets,
            epoch_num=int(epoch),
            annealing_step=int(lcfg.edl_annealing_steps),
            device=device,
        )
        l_edl = nll + kl

        # DDVR
        if batch.price is None:
            l_price = out["z_func"].new_tensor(0.0)
        else:
            l_price = ddvr_price_contrastive(
                out["z_func"],
                batch.price,
                delta=float(m.ddvr.delta_yuan),
                margin=float(m.ddvr.price_margin),
            )
        if out.get("z_func_style") is not None:
            # Sec. 3.1: same handset under cosmetic-only perturbation -> z_func should be invariant.
            l_style = ((out["z_func"] - out["z_func_style"]) ** 2).sum(dim=-1).mean()
        else:
            # Fallback when style tensors are absent (e.g., pure tabular pipelines).
            l_style = ddvr_style_invariance(out["z_func"], targets)
        l_recon = ddvr_reconstruction(out["x_hat_v"], batch.images)
        l_ddvr = l_price + float(lcfg.alpha1_style) * l_style + float(lcfg.alpha2_recon) * l_recon

        # Counterfactual KL hinge
        eps_m = [float(x) for x in list(lcfg.cf_eps)]
        l_cf = counterfactual_kl_hinge(model, batch, out["p_hat"], eps_m, inference=False)

        # Ordinal pricing + DAG
        l_ord = ordinal_price_loss(model.ucgb.pricing, float(m.ucgb.gamma))
        if getattr(model, "_ablation_no_vcci", False):
            h = out["z_func"].new_tensor(0.0)
        else:
            h = dag_penalty(out["A"])
        l_dag = float(lcfg.mu_dag) * h

        total = (
            l_edl
            + float(lcfg.lambda_DDVR) * l_ddvr
            + float(lcfg.lambda_cf) * l_cf
            + float(lcfg.lambda_ord) * l_ord
            + l_dag
        )
        return LossBreakdown(
            total=total,
            edl_nll=nll,
            edl_kl=kl,
            ddvr=l_ddvr,
            cf=l_cf,
            ord=l_ord,
            dag_h=h,
        )
