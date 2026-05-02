# ValuAgent Architecture

## Pipeline

1. **DDVR** consumes the primary listing image and emits `(z_func, z_cosm, x_hat_v)`.
2. **VCCI** consumes modality tokens `(vision from z_func, text BERT CLS, structured MLP)` and a learnable DAG `A`.
3. **UCGB** consumes fused `z_agg` and emits Dirichlet `alpha`, expected grade probabilities, uncertainties, and price intervals.

## Module map

- `valuagent/models/ddvr/` — ViT backbone + dual heads + transposed-conv decoder; `L_style` uses a cosmetic-only second view when `images_style` is present (Sec. 3.1).
- `valuagent/models/vcci/` — modality tokenizers, NOTEARS adjacency, DAG-guided fusion implementing \(\tilde{z}_m=z_m+\sum_{m'}a_{m'm}\mathrm{Attn}(z_m,z_{m'})\) (per-parent MHA messages, no parent-mass renormalization), counterfactual hooks.
- `valuagent/models/ucgb/` — evidential Dirichlet head + uncertainty split + ordinal pricing intervals.
- `valuagent/models/baselines/` — B1–B10 implementations aligned to Sec. 4 naming.
- `valuagent/engine/` — training loop (AMP, EMA, optional augmented Lagrangian dual on NOTEARS).
- `valuagent/harness/` — programmatic smoke forwards, loss scalars, and static call graph text for debugging.
- `valuagent/mcp/` — optional MCP (stdio) server exposing the same harness operations to IDE clients (`pip install 'valuagent[mcp]'`).
- `valuagent/metrics/` — Acc-1, boundary Acc-1, MAE with brand clipping, 15-bin ECE, consistency.
- `valuagent/analysis/` — matplotlib generators for main paper + appendix figures.
- `valuagent/llm_api/` — diagnostic multimodal chat probes (not main-table baselines).

## Losses

See `valuagent/losses/total_loss.py` for the end-to-end objective matching Eq. (7) in the paper.

## Extension points

- Swap `timm` ViT weights for platform-specific pretraining.
- Replace synthetic dataset with Parquet/JSONL loaders in `valuagent/data/dataset.py`.
- Add governance hooks (prompt versioning, model revision pinning) around `valuagent/llm_api/`.
