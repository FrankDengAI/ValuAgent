# Data layout (repository root: `code/data/`)

- `raw/` — immutable dumps from partners (gitignored): JSONL shards, Parquet, or image folders.
- `processed/` — tokenized or resized caches (gitignored).
- `manifests/` — small committed CSV/JSON pointers to shards (paths relative to your machine).

Populate `raw/` yourself; `SecondHandMobileDataset` reads JSONL when `cfg.data.root` is set.
