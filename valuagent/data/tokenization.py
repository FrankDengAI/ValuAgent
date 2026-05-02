from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoTokenizer


@dataclass(frozen=True, slots=True)
class BertTokenizerConfig:
    pretrained: str = "bert-base-uncased"
    max_length: int = 128


def build_bert_tokenizer(cfg: BertTokenizerConfig) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(cfg.pretrained, use_fast=True)
