from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from mcp.server.fastmcp import FastMCP
from omegaconf import OmegaConf

from valuagent.harness.call_graph import get_call_graph_markdown
from valuagent.harness.session import ValuAgentHarness, resolve_config_path
from valuagent.utils.compose_config import merge_hydra_like_experiment
from valuagent.utils.config import as_plain_dict, merge_with_cli

mcp = FastMCP(
    "valuagent",
    instructions=(
        "ValuAgent research harness: merge experiment YAML, inspect tensor shapes, "
        "scalar loss terms, and read the static call graph."
    ),
)


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, default=str)


@mcp.tool()
def valuagent_merge_experiment_config(config_path: str) -> str:
    """Load ``defaults:`` merged experiment YAML and return a small resolved summary dict."""
    path = resolve_config_path(config_path)
    cfg = merge_hydra_like_experiment(path)
    cfg = merge_with_cli(cfg, [])
    summary = {
        "resolved_config_path": str(path),
        "model_name": str(OmegaConf.select(cfg, "model.name") or ""),
        "device": str(cfg.get("device", "")),
        "num_classes": int(OmegaConf.select(cfg, "model.num_classes") or 0),
        "output_dir": str(cfg.get("output_dir", "")),
    }
    return _json(summary)


def torch_device_from_cfg(cfg: Any) -> torch.device:
    return torch.device(str(cfg.device) if torch.cuda.is_available() else "cpu")


@mcp.tool()
def valuagent_forward_shapes(
    config_path: str,
    inference: bool = True,
    batch_size: int = 2,
) -> str:
    """Run one forward on synthetic data; return tensor shapes for batch and model outputs."""
    path = resolve_config_path(config_path)
    cfg = merge_hydra_like_experiment(path)
    cfg = merge_with_cli(cfg, [])
    h = ValuAgentHarness(cfg, torch_device_from_cfg(cfg))
    return _json(h.forward_shapes(inference=inference, batch_size=int(batch_size)))


@mcp.tool()
def valuagent_loss_breakdown(config_path: str, epoch: int = 0, batch_size: int = 2) -> str:
    """Scalar TotalLoss components for one batch (ValuAgent only)."""
    path = resolve_config_path(config_path)
    cfg = merge_hydra_like_experiment(path)
    cfg = merge_with_cli(cfg, [])
    h = ValuAgentHarness(cfg, torch_device_from_cfg(cfg))
    return _json(h.loss_breakdown(epoch=int(epoch), batch_size=int(batch_size)))


@mcp.tool()
def valuagent_config_tree(config_path: str, max_depth: int = 4) -> str:
    """Return a shallow plain dict tree for quick inspection (truncated depth)."""
    path = resolve_config_path(config_path)
    cfg = merge_hydra_like_experiment(path)
    cfg = merge_with_cli(cfg, [])

    def clip(obj: Any, depth: int) -> Any:
        if depth <= 0:
            return "…"
        if isinstance(obj, dict):
            return {k: clip(v, depth - 1) for k, v in list(obj.items())[:40]}
        if isinstance(obj, (list, tuple)):
            return [clip(v, depth - 1) for v in obj[:20]]
        return obj

    tree = clip(as_plain_dict(cfg), int(max_depth))
    return _json(tree)


@mcp.resource("resource://valuagent/call-graph")
def valuagent_call_graph_resource() -> str:
    """Static Markdown describing train/eval/inference call order."""
    return get_call_graph_markdown()


@mcp.resource("resource://valuagent/repo-root")
def valuagent_repo_root_resource() -> str:
    return str(Path(__file__).resolve().parents[2])
