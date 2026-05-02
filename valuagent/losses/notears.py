from __future__ import annotations

import torch

from valuagent.models.vcci.sparse_dag import notears_h


def dag_penalty(A: torch.Tensor) -> torch.Tensor:
    """Scalar NOTEARS acyclicity penalty h(A)."""
    return notears_h(A)
