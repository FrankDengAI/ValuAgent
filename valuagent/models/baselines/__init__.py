"""Baseline models (B1–B10); each submodule self-registers into ``MODEL_REGISTRY``."""

from valuagent.models.baselines import (  # noqa: F401
    b10_ordinalnet,
    b1_vit_image,
    b2_bert_text,
    b3_mlp_spec,
    b4_concat_fusion,
    b5_cross_attn,
    b6_vilbert,
    b7_clip_ft,
    b8_blip2,
    b9_pipeline,
)

__all__ = [
    "b1_vit_image",
    "b2_bert_text",
    "b3_mlp_spec",
    "b4_concat_fusion",
    "b5_cross_attn",
    "b6_vilbert",
    "b7_clip_ft",
    "b8_blip2",
    "b9_pipeline",
    "b10_ordinalnet",
]
