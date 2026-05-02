# Artifacts layout

- `checkpoints/` — training snapshots (`*.pt`), one subfolder per run id when using `CheckpointManager`.
- `weights/dummy/` — tiny committed tensors for CI and offline layout tests (not trained ValuAgent weights).
- `weights/pretrained/` — optional vendor dumps you place locally (ignored by git except README).
- `exports/` — ONNX / TorchScript / bundled audit JSON for deployment experiments.

Large real checkpoints should stay outside git or use Git LFS; only `weights/dummy/` ships placeholder files.
