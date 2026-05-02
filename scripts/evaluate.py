from __future__ import annotations

import argparse

import torch

import valuagent.models  # noqa: F401
from valuagent.data.dataloader import build_dataloaders
from valuagent.engine.evaluator import Evaluator
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.config import merge_with_cli
from valuagent.utils.logging_utils import get_logger, setup_logging
from valuagent.utils.registry import build_model_from_cfg
from valuagent.utils.seed import seed_everything


def main() -> None:
    setup_logging()
    log = get_logger("evaluate")
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, default="")
    args, _rest = p.parse_known_args()
    cfg = merge_hydra_like_experiment(args.config)
    cfg = merge_with_cli(cfg)
    seed_everything(int(cfg.seed))
    device = torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg).to(device)
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(payload["model"], strict=False)
    loaders = build_dataloaders(cfg)
    m = Evaluator(cfg, device).evaluate(model, loaders["test"], passes=5)
    log.info("test metrics: %s", m)


if __name__ == "__main__":
    main()
