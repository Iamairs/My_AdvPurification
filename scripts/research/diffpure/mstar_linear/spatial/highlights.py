"""Inspect bright-region RMSE bounds from fixed thumbnails with the original inputs on CPU."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.spatial import highlights


if __name__ == "__main__":
    torch.set_num_threads(3)
    highlights.run(resources.configuration())
