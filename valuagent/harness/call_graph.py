from __future__ import annotations

CALL_GRAPH_MARKDOWN = """# ValuAgent core call graph

## Training entry

`scripts/train.py`
→ `merge_hydra_like_experiment` + `merge_with_cli` (`valuagent/utils/compose_config.py`, `valuagent/utils/config.py`)
→ `seed_everything` (`valuagent/utils/seed.py`)
→ `build_dataloaders` (`valuagent/data/dataloader.py`)
→ `build_model_from_cfg` (`valuagent/utils/registry.py`) → `ValuAgentModel` or baseline
→ `Trainer.fit` (`valuagent/engine/trainer.py`)

## One training step (ValuAgent)

`Trainer.fit` inner loop:
→ `_to_device(ListingBatch)` (same file)
→ `ValuAgentModel.forward(..., inference=False)` (`valuagent/models/valuagent.py`)
  → `DDVRModule` / multiview branch (`valuagent/models/ddvr/ddvr_module.py`)
  → `VCCIModule` (`valuagent/models/vcci/vcci_module.py`)
  → `UCGBModule` (`valuagent/models/ucgb/ucgb_module.py`)
→ `TotalLoss` (`valuagent/losses/total_loss.py`)
  → EDL + DDVR terms + counterfactual hinge + ordinal + DAG / ablation gates
→ backward through `GradScaler` + `clip_grad_norm_` + optimizer (`valuagent/engine/optim.py`)
→ `AugmentedLagrangianDAG.dual_update` on `dag_penalty(vcci.dag.A())` (`valuagent/engine/lagrangian.py`)
→ validation: `Evaluator.evaluate` (`valuagent/engine/evaluator.py`)
→ `CheckpointManager.save` (`valuagent/io/checkpoint_manager.py`)

## Evaluation entry

`scripts/evaluate.py`
→ same config merge as training
→ `Evaluator.evaluate` → metrics in `valuagent/metrics/`

## Inference / export

`scripts/inference.py` → `ValuAgentModel.forward(..., inference=True)`
`scripts/export_serving_bundle.py` → `save_serving_bundle` (`valuagent/io/torch_export.py`)

## Harness (programmatic debug)

`ValuAgentHarness` (`valuagent/harness/session.py`) mirrors the forward + loss path without the full epoch loop.
"""


def get_call_graph_markdown() -> str:
    return CALL_GRAPH_MARKDOWN
