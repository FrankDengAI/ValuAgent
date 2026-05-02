# Datasets

## SecondHand-Mobile-1M (schema)

Each listing contains:

- Up to six RGB images resized to `224×224` (single primary view in `images`; optional `images_multiview` stacks the same count per batch when enabled in the loader).
- Title and description tokenized with BERT (`max_length=128`).
- A 25-D hardware vector `x_s`, battery health `b∈[0,1]`, and accessory binary flags `x_a`.
- Logged transaction price `v` (CNY) and certified ordinal grade in `{S,A,B,C}`.

## Repository paths

- `data/raw/` — partner dumps (ignored by git); keep one JSONL or Parquet shard per split or symlink to shared storage.
- `data/processed/` — optional resized crops or LMDB caches.
- `data/manifests/` — split manifests (see `data/manifests/example_split_manifest.json`) listing shard paths and row filters.

## Manifest format

Each manifest entry should identify files the dataloader can open and optional metadata (`brand_id`, date bounds) used for stratified sampling. The shipped example is minimal; production manifests should include checksums or version tags for audit.

## Synthetic mode

`valuagent.data.synthetic` generates stratified labels for smoke tests without proprietary dumps. Enable it via `configs/data/synthetic.yaml` and the `smoke` experiment defaults.

## Optional style view

When `images_style` is present in collated batches, DDVR style invariance uses the functional embedding difference between the primary and cosmetic-only view (see paper Sec. 3.1).
