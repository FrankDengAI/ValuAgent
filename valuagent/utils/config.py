from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str | Path, overrides: list[str] | None = None) -> DictConfig:
    """Load a primary YAML and optional list of Hydra-like overrides (`k=v`)."""
    cfg = OmegaConf.load(config_path)
    if overrides:
        ov = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, ov)
    OmegaConf.resolve(cfg)
    return cfg


def merge_with_cli(cfg: DictConfig, argv: list[str] | None = None) -> DictConfig:
    """Merge dotlist overrides from argv after ``--``. Pass ``[]`` to skip overrides."""
    if argv is None:
        argv = sys.argv[1:]
    if "--" in argv:
        idx = argv.index("--")
        dotlist = argv[idx + 1 :]
        if dotlist:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))
            OmegaConf.resolve(cfg)
    return cfg


def dump_cfg(cfg: DictConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, Path(path))


def as_plain_dict(cfg: DictConfig) -> dict[str, Any]:
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
