from __future__ import annotations

import sys

from omegaconf import OmegaConf

from valuagent.utils.config import merge_with_cli


def test_merge_with_cli_empty_list_ignores_sys_argv_overrides():
    cfg = OmegaConf.create({"model": {"lr": 1.0}})
    old = sys.argv
    try:
        sys.argv = ["prog", "--config", "x", "--", "model.lr=2.0"]
        out = merge_with_cli(cfg, [])
        assert float(out.model.lr) == 1.0
    finally:
        sys.argv = old


def test_merge_with_cli_none_uses_sys_argv():
    cfg = OmegaConf.create({"model": {"lr": 1.0}})
    old = sys.argv
    try:
        sys.argv = ["prog", "--", "model.lr=2.0"]
        out = merge_with_cli(cfg, None)
        assert float(out.model.lr) == 2.0
    finally:
        sys.argv = old
