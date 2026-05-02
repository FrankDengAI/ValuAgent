from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

import valuagent.models  # noqa: F401
from valuagent.io.torch_export import save_serving_bundle
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.config import merge_with_cli
from valuagent.utils.registry import build_model_from_cfg
from valuagent.utils.seed import seed_everything


def _cfg_digest(cfg_path: Path) -> str:
    raw = cfg_path.read_bytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Export a torch bundle for deployment smoke tests.")
    p.add_argument("--config", type=str, default=str(root / "configs" / "experiment" / "smoke.yaml"))
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Output path (.pt). Default: artifacts/exports/serving_bundle_<run_id>.pt",
    )
    args, _unknown = p.parse_known_args()
    cfg_path = Path(args.config).resolve()
    cfg = merge_hydra_like_experiment(cfg_path)
    cfg = merge_with_cli(cfg)
    seed_everything(int(cfg.seed))
    device = torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")
    model = build_model_from_cfg(cfg).to(device)
    model.eval()
    run_id = str(cfg.paths.run_id) if hasattr(cfg, "paths") and cfg.paths is not None else "export"
    out = Path(args.out) if args.out else root / "artifacts" / "exports" / f"serving_bundle_{run_id}.pt"
    digest = _cfg_digest(cfg_path)
    save_serving_bundle(
        model,
        out,
        meta={
            "config_path": str(cfg_path),
            "config_sha256_prefix": digest,
            "run_id": run_id,
            "bundle_format": "valuagent.serving.v1",
        },
    )
    print("Wrote", out.resolve())


if __name__ == "__main__":
    main()
