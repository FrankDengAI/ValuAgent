Reserved for exported inference bundles.

The default research workflow writes `serving_bundle_<run_id>.pt` via `scripts/export_serving_bundle.py` (PyTorch `state_dict` plus metadata). TorchScript or ONNX exports can share this directory with distinct filenames and a small sidecar JSON documenting schema version and input tensor layouts.
