from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def code_root() -> Path:
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    code_root: Path
    artifacts_root: Path
    checkpoints_dir: Path
    dummy_weights_dir: Path
    logs_dir: Path
    exports_dir: Path
    run_id: str

    @staticmethod
    def from_cfg(cfg: DictConfig) -> ProjectPaths:
        root = code_root()
        p = OmegaConf.select(cfg, "paths") or OmegaConf.create({})
        ar = root / str(p.get("artifacts_root", "artifacts"))
        rid = str(p.get("run_id", "default_run"))
        return ProjectPaths(
            code_root=root,
            artifacts_root=ar,
            checkpoints_dir=ar / str(p.get("checkpoints_subdir", "checkpoints")) / rid,
            dummy_weights_dir=ar / str(p.get("dummy_weights_subdir", "weights/dummy")),
            logs_dir=ar / str(p.get("logs_subdir", "logs")) / rid,
            exports_dir=ar / str(p.get("exports_subdir", "exports")),
            run_id=rid,
        )
