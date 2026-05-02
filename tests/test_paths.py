from __future__ import annotations

from omegaconf import OmegaConf

from valuagent.paths import ProjectPaths, code_root


def test_code_root():
    assert (code_root() / "valuagent").is_dir()


def test_project_paths_from_cfg():
    cfg = OmegaConf.create({"paths": {"artifacts_root": "artifacts", "run_id": "pytest"}})
    p = ProjectPaths.from_cfg(cfg)
    assert "pytest" in str(p.checkpoints_dir)
