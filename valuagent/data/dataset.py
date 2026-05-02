from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import Dataset

from valuagent.data.synthetic import SyntheticListingGenerator
from valuagent.data.tokenization import BertTokenizerConfig, build_bert_tokenizer
from valuagent.data.style_augment import cosmetic_style_view
from valuagent.data.transforms import build_image_transforms
from valuagent.schema import ListingBatch


def _dummy_rgb(size: int = 224) -> Image.Image:
    arr = torch.randint(0, 255, (size, size, 3), dtype=torch.uint8).numpy()
    return Image.fromarray(arr)


@dataclass(slots=True)
class SecondHandMobileDataset(Dataset):
    """In-memory synthetic dataset or JSONL-backed listings.

    For real corpora, replace `_load_rows` with a streaming Parquet/JSONL iterator.
    """

    rows: list[dict[str, Any]]
    tokenizer_cfg: BertTokenizerConfig
    split: Literal["train", "val", "test"]
    image_size: int = 224

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer_cfg: BertTokenizerConfig,
        split: Literal["train", "val", "test"],
        image_size: int = 224,
    ) -> None:
        self.rows = rows
        self.tokenizer_cfg = tokenizer_cfg
        self.split = split
        self.image_size = image_size
        self._tok = build_bert_tokenizer(tokenizer_cfg)
        self._img_tf = build_image_transforms(image_size, split=split)

    @classmethod
    def from_config(cls, cfg: DictConfig, split: Literal["train", "val", "test"]) -> SecondHandMobileDataset:
        data_cfg = cfg.data
        root = str(data_cfg.get("root", ""))
        n = int(data_cfg.get({"train": "train_samples", "val": "val_samples", "test": "test_samples"}[split]))
        spec_dim = int(data_cfg.get("spec_dim", 25))
        acc_dim = int(data_cfg.get("accessory_dim", 8))
        seed = int(data_cfg.get("synthetic_seed", 123)) + {"train": 0, "val": 1, "test": 2}[split]

        rows: list[dict[str, Any]] = []
        if root:
            rows = _load_rows_from_jsonl(Path(root) / f"{split}.jsonl")
        else:
            gen = SyntheticListingGenerator(seed=seed, spec_dim=spec_dim, accessory_dim=acc_dim)
            rows = [gen.sample_row() for _ in range(n)]

        tok_cfg = BertTokenizerConfig(
            pretrained=str(cfg.model.get("bert_pretrained", "bert-base-uncased")),
            max_length=int(cfg.model.get("text_max_length", 128)),
        )
        return cls(rows=rows, tokenizer_cfg=tok_cfg, split=split, image_size=int(cfg.model.get("image_size", 224)))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        text = f"{r.get('title','')} {r.get('description','')}".strip()
        enc = self._tok(
            text,
            truncation=True,
            max_length=self.tokenizer_cfg.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        # Primary image: synthetic uses random tensor image; real rows may provide paths.
        if "image" in r and isinstance(r["image"], torch.Tensor):
            img = r["image"]
        elif "image_path" in r:
            img = Image.open(r["image_path"]).convert("RGB")
            img = self._img_tf(img)
        else:
            img = self._img_tf(_dummy_rgb(self.image_size))

        out: dict[str, Any] = {
            "images": img,
            "text_input_ids": enc["input_ids"].squeeze(0),
            "text_attention_mask": enc["attention_mask"].squeeze(0),
            "specs": r["specs"].float(),
            "battery": r["battery"].float(),
            "accessories": r["accessories"].float(),
            "price": r.get("price"),
            "grade": r["grade"].long(),
            "brand_id": r["brand_id"].long(),
            "listing_id": r.get("listing_id", str(idx)),
        }
        if self.split == "train":
            out["images_style"] = cosmetic_style_view(img)
            out["images_multiview"] = torch.stack([img, cosmetic_style_view(img)], dim=0)
        return out


def _load_rows_from_jsonl(path: Path) -> list[dict[str, Any]]:
    import json

    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        # Expect tensors serialized? For real use, store paths + numpy; here we only define API.
        rows.append(obj)
    return rows


def collate_listing_batch(samples: list[dict[str, Any]]) -> ListingBatch:
    images = torch.stack([s["images"] for s in samples], dim=0)
    text_input_ids = torch.stack([s["text_input_ids"] for s in samples], dim=0)
    text_attention_mask = torch.stack([s["text_attention_mask"] for s in samples], dim=0)
    specs = torch.stack([s["specs"] for s in samples], dim=0)
    battery = torch.stack([s["battery"] for s in samples], dim=0)
    accessories = torch.stack([s["accessories"] for s in samples], dim=0)
    grade = torch.stack([s["grade"] for s in samples], dim=0)
    brand_id = torch.stack([s["brand_id"] for s in samples], dim=0)
    prices = [s.get("price") for s in samples]
    price_tensor = None
    if prices and all(p is not None for p in prices):
        price_tensor = torch.stack(
            [p if torch.is_tensor(p) else torch.tensor(p, dtype=torch.float32) for p in prices],
            dim=0,
        )
    listing_ids = [str(s.get("listing_id", "")) for s in samples]
    style_tensors = [s.get("images_style") for s in samples]
    images_style = None
    if all(x is not None and torch.is_tensor(x) for x in style_tensors):
        images_style = torch.stack(style_tensors, dim=0)
    mv_tensors = [s.get("images_multiview") for s in samples]
    images_multiview = None
    if all(x is not None and torch.is_tensor(x) for x in mv_tensors):
        shapes = {tuple(x.shape) for x in mv_tensors}
        if len(shapes) == 1:
            images_multiview = torch.stack(mv_tensors, dim=0)
    return ListingBatch(
        images=images,
        text_input_ids=text_input_ids,
        text_attention_mask=text_attention_mask,
        specs=specs,
        battery=battery,
        accessories=accessories,
        price=price_tensor,
        grade=grade,
        brand_id=brand_id,
        images_multiview=images_multiview,
        images_style=images_style,
        listing_id=listing_ids,
    )
