from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from valuagent.engine.ema import ModelEMA
from valuagent.engine.evaluator import Evaluator
from valuagent.engine.lagrangian import AugmentedLagrangianDAG
from valuagent.engine.optim import build_optimizer, build_scheduler
from valuagent.losses.notears import dag_penalty
from valuagent.losses.total_loss import TotalLoss
from valuagent.io.checkpoint_manager import CheckpointManager
from valuagent.models.valuagent import ValuAgentModel
from valuagent.paths import ProjectPaths
from valuagent.schema import ListingBatch
from valuagent.utils.distributed import is_main_process
from valuagent.utils.logging_utils import get_logger, log_kv


@dataclass(slots=True)
class TrainState:
    epoch: int = 0
    global_step: int = 0


class Trainer:
    """Single-GPU / DDP-friendly training loop with AMP + optional EMA."""

    def __init__(self, cfg: DictConfig, model: nn.Module, device: torch.device) -> None:
        self.cfg = cfg
        self.model = model
        self.device = device
        self.logger = get_logger("valuagent.trainer")
        self.use_amp = bool(cfg.trainer.get("amp", True)) and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.accum_steps = int(cfg.trainer.get("accum_steps", 1))
        self.grad_clip = float(cfg.model.optim.grad_clip_norm)
        self.ema = (
            ModelEMA(model, decay=float(cfg.model.ema.decay))
            if bool(cfg.model.ema.enabled)
            else None
        )
        self.lagr = AugmentedLagrangianDAG(
            rho=float(cfg.model.lagrangian.rho),
            dual_lr=float(cfg.model.lagrangian.dual_lr),
        )
        self.loss_fn = TotalLoss(cfg) if isinstance(model, ValuAgentModel) else None

    def fit(self, loaders: dict[str, DataLoader]) -> None:
        train = loaders["train"]
        val = loaders["val"]
        opt = build_optimizer(self.model, self.cfg)
        sched = build_scheduler(opt, self.cfg, steps_per_epoch=max(1, len(train)))
        out_dir = Path(str(self.cfg.output_dir))
        out_dir.mkdir(parents=True, exist_ok=True)
        proj_paths = ProjectPaths.from_cfg(self.cfg)
        proj_paths.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        proj_paths.logs_dir.mkdir(parents=True, exist_ok=True)
        ckpt_mgr = CheckpointManager(proj_paths)
        state = TrainState()
        evalr = Evaluator(self.cfg, self.device)

        for epoch in range(int(self.cfg.model.optim.max_epochs)):
            state.epoch = epoch
            self.model.train()
            pbar = tqdm(train, desc=f"train {epoch}", leave=False)
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(pbar):
                b = self._to_device(batch)
                with autocast(enabled=self.use_amp):
                    if isinstance(self.model, ValuAgentModel):
                        assert self.loss_fn is not None
                        out = self.model(b, inference=False)
                        br = self.loss_fn(self.model, b, out, epoch=epoch, device=self.device)
                        loss = br.total
                    else:
                        out = self.model(b, inference=False)
                        logits = out["logits"]
                        loss = torch.nn.functional.cross_entropy(logits, b.grade)

                self.scaler.scale(loss / self.accum_steps).backward()
                if (step + 1) % self.accum_steps == 0:
                    if self.grad_clip > 0:
                        self.scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(opt)
                    self.scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    if self.ema is not None:
                        self.ema.update(self.model)
                    state.global_step += 1

                pbar.set_postfix(loss=float(loss.detach().cpu()))

            # dual update on NOTEARS constraint signal
            with torch.no_grad():
                if isinstance(self.model, ValuAgentModel):
                    hb = dag_penalty(self.model.vcci.dag.A())
                    self.lagr.dual_update(hb)

            if is_main_process():
                mdl = self.ema.shadow if self.ema is not None else self.model
                metrics = evalr.evaluate(mdl, val, passes=int(self.cfg.trainer.get("consistency_passes", 5)))
                log_kv(
                    self.logger,
                    "val",
                    {
                        "epoch": epoch,
                        "acc1": round(metrics.acc1, 4),
                        "bnd": round(metrics.bnd_acc1, 4),
                        "mae": round(metrics.mae, 4),
                        "ece": round(metrics.ece, 4),
                    },
                )
                mdict = {
                    "acc1": float(metrics.acc1),
                    "ece": float(metrics.ece),
                    "bnd": float(metrics.bnd_acc1),
                    "consistency": float(metrics.consistency),
                }
                if metrics.mae == metrics.mae:
                    mdict["mae"] = float(metrics.mae)
                ckpt_mgr.save(
                    model=mdl,
                    optimizer=opt,
                    epoch=epoch,
                    tag="last",
                    metrics=mdict,
                    extra={"output_dir": str(out_dir)},
                )
                ckpt_mgr.symlink_best("acc1")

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
