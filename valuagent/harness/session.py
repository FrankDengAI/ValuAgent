from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from valuagent.harness.serialize import shapes_tree
from valuagent.losses.total_loss import LossBreakdown, TotalLoss
from valuagent.models.valuagent import ValuAgentModel
from valuagent.schema import ListingBatch


def code_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_config_path(config_path: str | Path) -> Path:
    p = Path(config_path)
    if p.is_absolute():
        return p.resolve()
    return (code_root() / p).resolve()


def listing_batch_fields(batch: ListingBatch) -> dict[str, Any]:
    return {f.name: getattr(batch, f.name) for f in fields(batch)}


def listing_batch_to_device(batch: ListingBatch, device: torch.device) -> ListingBatch:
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


class ValuAgentHarness:
    """Minimal forward + loss wiring for debugging, MCP tools, and CI hooks."""

    def __init__(self, cfg: DictConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._model: torch.nn.Module | None = None
        self._batch: ListingBatch | None = None

    @classmethod
    def from_experiment_path(
        cls,
        config_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        cli_argv: list[str] | None = None,
    ) -> ValuAgentHarness:
        from valuagent.utils.compose_config import merge_hydra_like_experiment
        from valuagent.utils.config import merge_with_cli
        from valuagent.utils.seed import seed_everything

        path = resolve_config_path(config_path)
        cfg = merge_hydra_like_experiment(path)
        cfg = merge_with_cli(cfg, cli_argv)
        seed_everything(int(cfg.seed))
        dev = torch.device(device) if isinstance(device, str) else device
        return cls(cfg, dev)

    def build_model(self) -> torch.nn.Module:
        import valuagent.models  # noqa: F401
        from valuagent.utils.registry import build_model_from_cfg

        self._model = build_model_from_cfg(self.cfg).to(self.device)
        self._model.train()
        return self._model

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            self.build_model()
        assert self._model is not None
        return self._model

    def sample_batch(self, *, split: str = "train", n: int = 2) -> ListingBatch:
        from valuagent.data.dataset import SecondHandMobileDataset, collate_listing_batch

        ds = SecondHandMobileDataset.from_config(self.cfg, split=split)
        rows = [ds[i] for i in range(min(n, len(ds)))]
        self._batch = collate_listing_batch(rows)
        return self._batch

    def forward_shapes(self, *, inference: bool, batch_size: int = 2) -> dict[str, Any]:
        batch = self.sample_batch(n=batch_size)
        b = listing_batch_to_device(batch, self.device)
        self.model.eval() if inference else self.model.train()
        with torch.no_grad():
            out = self.model(b, inference=inference)
        return {
            "inference": inference,
            "batch": shapes_tree(listing_batch_fields(b)),
            "outputs": shapes_tree(dict(out)),
        }

    def loss_breakdown(self, *, epoch: int = 0, batch_size: int = 2) -> dict[str, Any]:
        m = self.model
        if not isinstance(m, ValuAgentModel):
            return {"error": "TotalLoss path requires ValuAgentModel", "model": type(m).__name__}
        batch = listing_batch_to_device(self.sample_batch(n=batch_size), self.device)
        m.train()
        out = m(batch, inference=False)
        br: LossBreakdown = TotalLoss(self.cfg)(m, batch, out, epoch=epoch, device=self.device)

        def _s(x: torch.Tensor) -> float:
            return float(x.detach().cpu().item())

        return {
            "total": _s(br.total),
            "edl_nll": _s(br.edl_nll),
            "edl_kl": _s(br.edl_kl),
            "ddvr": _s(br.ddvr),
            "cf": _s(br.cf),
            "ord": _s(br.ord),
            "dag_h": _s(br.dag_h),
        }

    def merged_config_summary(self) -> dict[str, Any]:
        return {
            "model_name": str(OmegaConf.select(self.cfg, "model.name") or ""),
            "device": str(self.cfg.get("device", "")),
            "num_classes": int(OmegaConf.select(self.cfg, "model.num_classes") or 0),
            "output_dir": str(self.cfg.get("output_dir", "")),
        }

    def dump_json(self, obj: Any) -> str:
        return json.dumps(obj, indent=2, default=str)
