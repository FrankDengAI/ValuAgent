# Serving (optional)

This directory is reserved for a thin HTTP or gRPC wrapper around a loaded `ValuAgent` checkpoint.

The library ships **serialization helpers** in `valuagent/io/torch_export.py` and `scripts/export_serving_bundle.py`, which write a portable `torch.save` bundle under `artifacts/exports/`. A production service must add request validation, batching, authentication, and monitoring outside this research repo.
