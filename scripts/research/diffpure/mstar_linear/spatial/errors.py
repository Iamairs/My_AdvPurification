"""Regenerate paired error, class and 2x2 diagnostics on CPU using saved per-chip metrics."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.spatial import errors


if __name__ == "__main__":
    torch.set_num_threads(3)
    cfg = resources.configuration()
    for plan in ("dev", "dev_repeat", "test"):
        errors.run(cfg, plan)
