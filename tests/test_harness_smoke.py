from __future__ import annotations

import os
from pathlib import Path

import pytest

from valuagent.harness.call_graph import get_call_graph_markdown
from valuagent.harness.session import ValuAgentHarness


def test_harness_merged_config_summary_fast():
    root = Path(__file__).resolve().parents[1]
    h = ValuAgentHarness.from_experiment_path(
        root / "configs" / "experiment" / "smoke.yaml",
        device="cpu",
        cli_argv=[],
    )
    s = h.merged_config_summary()
    assert str(s.get("model_name", "")) == "valuagent"


def test_call_graph_markdown_non_empty():
    assert "Trainer" in get_call_graph_markdown()


@pytest.mark.skipif(
    os.environ.get("VALUAGENT_RUN_SLOW") != "1",
    reason="Touches HF BERT tokenizer + timm ViT; set VALUAGENT_RUN_SLOW=1 for full stack.",
)
def test_harness_sample_batch_and_forward_shapes_slow():
    root = Path(__file__).resolve().parents[1]
    h = ValuAgentHarness.from_experiment_path(
        root / "configs" / "experiment" / "smoke.yaml",
        device="cpu",
        cli_argv=[],
    )
    b = h.sample_batch(n=2)
    assert b.images.shape[0] == 2
    d = h.forward_shapes(inference=True, batch_size=2)
    assert d["outputs"]["p_hat"]["shape"] == [2, 4]
