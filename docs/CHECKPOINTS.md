# Checkpoints and weights

Training uses `CheckpointManager` (`valuagent/io/checkpoint_manager.py`) rooted at `artifacts/checkpoints/<run_id>/`.

- `last_epochXXXX.pt` — latest snapshot with optimizer state when available.
- `index.json` — machine-readable manifest for pruning and best selection.
- `best.pt` — copy or symlink to the best validation Acc-1 row.

Committed placeholders live in `artifacts/weights/dummy/` (run `python scripts/seed_artifacts.py` to regenerate).

**You must provide:** real partner data under `data/raw/` and trained checkpoints for paper numbers; nothing in `dummy/` is a trained ValuAgent release.
