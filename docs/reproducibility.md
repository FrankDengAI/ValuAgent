# Reproducibility

## Seeds

Training fixes RNG seeds for Python, NumPy, and Torch (CUDA deterministic mode optional).

## Metrics protocol

- **ECE**: 15 equal-width bins on max predicted probability.
- **Boundary Acc-1**: restrict to ground-truth grades A/B (encoding details in `valuagent/metrics/grading.py`).
- **Consistency**: `trainer.consistency_passes` stochastic forward passes (dropout ON where supported).

## Checkpoints

Training writes under `artifacts/checkpoints/<run_id>/` via `CheckpointManager` (`valuagent/io/checkpoint_manager.py`): rolling `last_epoch*.pt` files, `index.json`, and `best.pt` selected by validation Acc-1.

Legacy helpers `valuagent.engine.checkpoint.save_checkpoint` / `load_checkpoint` remain for one-off scripts.

## Export bundles

`python scripts/export_serving_bundle.py --config configs/experiment/smoke.yaml` writes `artifacts/exports/serving_bundle_<run_id>.pt` with `state_dict` and metadata (`valuagent/io/torch_export.py`).

## Placeholder weights

Run `make seed-artifacts` or `python scripts/seed_artifacts.py` to regenerate tiny tensors under `artifacts/weights/dummy/`. These files are layout fixtures, not trained checkpoints.
