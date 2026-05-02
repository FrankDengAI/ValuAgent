"""Import-time sanity check for CI images without a full training run."""

from __future__ import annotations

import sys


def main() -> int:
    import torch

    import valuagent.models  # noqa: F401

    _ = torch.__version__
    return 0


if __name__ == "__main__":
    sys.exit(main())
