# Contributing

- Use `ruff format` / `ruff check` before submitting patches.
- Keep public APIs typed (`from __future__ import annotations`).
- Prefer small PR-sized commits: one baseline / one figure / one metric at a time.

## Local checks

```bash
pip install -e ".[dev]"
pytest -q
```
