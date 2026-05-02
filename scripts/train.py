from __future__ import annotations

import argparse
from pathlib import Path

import torch

import valuagent.models  # noqa: F401 - register models
from valuagent.data.dataloader import build_dataloaders
from valuagent.engine.trainer import Trainer
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.config import merge_with_cli
from valuagent.utils.logging_utils import setup_logging
from valuagent.utils.registry import build_model_from_cfg
from valuagent.utils.seed import seed_everything


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    args, _rest = p.parse_known_args()
    cfg = merge_hydra_like_experiment(args.config)
    cfg = merge_with_cli(cfg)
    seed_everything(int(cfg.seed))

    device = torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders(cfg)
    model = build_model_from_cfg(cfg).to(device)
    Path(str(cfg.output_dir)).mkdir(parents=True, exist_ok=True)
    Trainer(cfg, model, device).fit(loaders)


if __name__ == "__main__":
    main()
