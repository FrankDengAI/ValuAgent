from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from valuagent.paths import ProjectPaths


@dataclass(slots=True)
class CheckpointRecord:
    epoch: int
    path: str
    metric_acc1: float | None = None
    metric_ece: float | None = None
    metric_mae: float | None = None


class CheckpointManager:
    """Checkpoints under ``artifacts/checkpoints/<run_id>/`` with ``index.json``."""

    def __init__(self, paths: ProjectPaths) -> None:
        self.paths = paths
        self.root = paths.checkpoints_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self._records: list[CheckpointRecord] = self._load_index()

    def _load_index(self) -> list[CheckpointRecord]:
        if not self.index_path.is_file():
            return []
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        return [CheckpointRecord(**r) for r in raw.get("checkpoints", [])]

    def _save_index(self) -> None:
        payload = {"checkpoints": [asdict(r) for r in self._records]}
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def save(
        self,
        *,
        model: torch.nn.Module,
        optimizer: Any,
        epoch: int,
        extra: dict[str, Any] | None = None,
        tag: str = "last",
        metrics: dict[str, float] | None = None,
    ) -> Path:
        name = f"{tag}_epoch{epoch:04d}.pt"
        path = self.root / name
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": int(epoch),
            "extra": extra or {},
        }
        torch.save(payload, path)
        m = metrics or {}
        rec = CheckpointRecord(
            epoch=int(epoch),
            path=str(path),
            metric_acc1=m.get("acc1"),
            metric_ece=m.get("ece"),
            metric_mae=m.get("mae"),
        )
        self._records = [r for r in self._records if r.path != str(path)]
        self._records.append(rec)
        self._records.sort(key=lambda r: r.epoch)
        self._save_index()
        self.prune_older_than(keep_last=5)
        return path

    def prune_older_than(self, keep_last: int) -> None:
        if keep_last <= 0 or len(self._records) <= keep_last:
            return
        by_epoch = sorted(self._records, key=lambda r: r.epoch)
        drop = by_epoch[:-keep_last]
        for r in drop:
            p = Path(r.path)
            if p.is_file():
                p.unlink(missing_ok=True)
        self._records = by_epoch[-keep_last:]
        self._save_index()

    def load_latest(self, model: torch.nn.Module, optimizer: Any | None = None) -> dict[str, Any]:
        if not self._records:
            raise FileNotFoundError("no checkpoints in index")
        last = max(self._records, key=lambda r: r.epoch)
        return self.load_path(Path(last.path), model=model, optimizer=optimizer)

    @staticmethod
    def load_path(path: Path, *, model: torch.nn.Module, optimizer: Any | None = None) -> dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)
        if optimizer is not None and ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        return ckpt

    def symlink_best(self, metric_key: str = "acc1") -> None:
        field = {"acc1": "metric_acc1", "ece": "metric_ece", "mae": "metric_mae"}.get(metric_key, "metric_acc1")
        scored = [r for r in self._records if getattr(r, field) is not None]
        if not scored:
            return
        best = max(scored, key=lambda r: getattr(r, field) or 0.0)
        dst = self.root / "best.pt"
        src = Path(best.path)
        if dst.is_file() or dst.is_symlink():
            dst.unlink(missing_ok=True)
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)
