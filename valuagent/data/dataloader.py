from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Sampler

from valuagent.data.dataset import SecondHandMobileDataset, collate_listing_batch


class StratifiedGradeSampler(Sampler[int]):
    """Sampler that preserves approximate global grade proportions each epoch."""

    def __init__(self, grades: np.ndarray, num_samples: int, seed: int) -> None:
        self.grades = grades.astype(np.int64)
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        idx = np.arange(len(self.grades))
        # Stratified shuffle: sample per-grade pools round-robin
        pools: dict[int, list[int]] = {}
        for i, g in enumerate(self.grades):
            pools.setdefault(int(g), []).append(int(i))
        for k in pools:
            rng.shuffle(pools[k])

        keys = sorted(pools.keys())
        ptr = {k: 0 for k in keys}
        out: list[int] = []
        while len(out) < self.num_samples:
            rng.shuffle(keys)
            progressed = False
            for k in keys:
                p = pools[k]
                if ptr[k] < len(p):
                    out.append(p[ptr[k]])
                    ptr[k] += 1
                    progressed = True
                    if len(out) >= self.num_samples:
                        break
            if not progressed:
                break
        if len(out) < self.num_samples:
            rest = rng.choice(idx, size=self.num_samples - len(out), replace=True).tolist()
            out.extend(int(x) for x in rest)
        yield from out[: self.num_samples]


def build_dataloaders(cfg: DictConfig) -> dict[str, DataLoader]:
    train_ds = SecondHandMobileDataset.from_config(cfg, split="train")
    val_ds = SecondHandMobileDataset.from_config(cfg, split="val")
    test_ds = SecondHandMobileDataset.from_config(cfg, split="test")

    if train_ds.rows:

        def _g(r):
            g = r["grade"]
            return int(g.item()) if torch.is_tensor(g) else int(g)

        grades = np.array([_g(r) for r in train_ds.rows], dtype=np.int64)
    else:
        grades = np.zeros(0, dtype=np.int64)
    use_strat = len(grades) == len(train_ds) and len(grades) > 0
    sampler = None
    shuffle = True
    if use_strat:
        sampler = StratifiedGradeSampler(grades, num_samples=len(train_ds), seed=int(cfg.seed))
        shuffle = False

    common = dict(
        num_workers=int(cfg.data.get("num_workers", 0)),
        pin_memory=bool(cfg.data.get("pin_memory", False)),
        collate_fn=collate_listing_batch,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.trainer.batch_size),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        drop_last=True,
        **common,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.trainer.batch_size),
        shuffle=False,
        drop_last=False,
        **common,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg.trainer.batch_size),
        shuffle=False,
        drop_last=False,
        **common,
    )
    return {"train": train_loader, "val": val_loader, "test": test_loader}
