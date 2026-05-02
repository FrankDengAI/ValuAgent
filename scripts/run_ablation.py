from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("ablation")
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Launch ablation runs (paper Table 2 style) via train.py subprocesses.")
    p.add_argument(
        "--config",
        type=str,
        default=str(root / "configs" / "experiment" / "smoke.yaml"),
        help="Base experiment YAML passed to scripts/train.py.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing.",
    )
    args, _rest = p.parse_known_args()
    cfg_path = Path(args.config).resolve()
    variants = [
        "model.ablation.no_ddvr=true",
        "model.ablation.no_vcci=true",
        "model.ablation.no_ucgb=true",
    ]
    for v in variants:
        cmd = [
            sys.executable,
            str(root / "scripts" / "train.py"),
            "--config",
            str(cfg_path),
            "--",
            v,
        ]
        if args.dry_run:
            log.info("dry-run: %s", " ".join(cmd))
            continue
        proc = subprocess.run(cmd, cwd=str(root))
        if proc.returncode != 0:
            log.warning("variant %r finished with code %s", v, proc.returncode)


if __name__ == "__main__":
    main()
