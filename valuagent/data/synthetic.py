from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass(slots=True)
class SyntheticListingGenerator:
    """Generate stratified pseudo-listings for smoke tests (no proprietary dumps)."""

    seed: int
    spec_dim: int = 25
    accessory_dim: int = 8
    n_brands: int = 37
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_rng", np.random.default_rng(self.seed))

    def sample_row(self) -> dict[str, torch.Tensor | float | int | str]:
        # Grade mix ~ paper: S 18%, A 36%, B 31%, C 15%
        grade = int(self._rng.choice(4, p=[0.18, 0.36, 0.31, 0.15]))
        grade_t = torch.tensor(grade, dtype=torch.long)
        brand_id = int(self._rng.integers(0, self.n_brands))

        # Price correlates with grade + brand noise (CNY-ish scale)
        base = float(5200 - grade * 900 + brand_id * 12)
        price = float(max(400.0, self._rng.normal(base, 220.0)))

        specs = self._rng.normal(0.0, 1.0, size=(self.spec_dim,)).astype(np.float32)
        battery = float(self._rng.uniform(0.55, 1.0))
        acc = (self._rng.random(size=(self.accessory_dim,)) > 0.55).astype(np.float32)

        title = f"phone listing brand={brand_id} grade_hint={grade}"
        return {
            "title": title,
            "description": "Synthetic description for unit tests. Cosmetic vs functional cues are randomized.",
            "specs": torch.from_numpy(specs),
            "battery": torch.tensor([battery], dtype=torch.float32),
            "accessories": torch.from_numpy(acc),
            "price": torch.tensor(price, dtype=torch.float32),
            "grade": grade_t,
            "brand_id": torch.tensor(brand_id, dtype=torch.long),
            "listing_id": f"syn_{self._rng.integers(0, 1_000_000_000)}",
        }
