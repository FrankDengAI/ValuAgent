from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def merge_hydra_like_experiment(cfg_path: str | Path) -> OmegaConf:
    """Merge ``defaults:`` entries the way Hydra would (lightweight, no Hydra runtime)."""
    cfg_path = Path(cfg_path)
    cfg = OmegaConf.load(cfg_path)
    defaults = cfg.pop("defaults", None)
    if defaults is None:
        OmegaConf.resolve(cfg)
        return cfg

    root = cfg_path.parents[2]  # code/  (…/code/configs/experiment/file.yaml)
    merged = OmegaConf.create()
    for item in list(defaults):
        if item in ("_self_", None) or str(item) == "_self_":
            continue
        if isinstance(item, (dict, DictConfig)):
            if len(item) != 1:
                raise ValueError(f"Unsupported defaults entry: {item}")
            key, val = next(iter(item.items()))
            if str(key) == "_self_":
                continue
            key2 = str(key).lstrip("/")
            if "@" not in key2:
                raise ValueError(f"Unsupported defaults key: {key}")
            pack, tgt = key2.split("@", 1)
            path = root / "configs" / pack / f"{str(val).strip()}.yaml"
            piece = OmegaConf.load(path)
            node = OmegaConf.create({tgt: piece})
            merged = OmegaConf.merge(merged, node)
        else:
            raise ValueError(f"Unsupported defaults item type: {type(item)}")

    merged = OmegaConf.merge(merged, cfg)
    OmegaConf.resolve(merged)
    return merged
