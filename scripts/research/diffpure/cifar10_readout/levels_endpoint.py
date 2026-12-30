"""Evaluate the no-generator control by replaying saved 100/100 targets on the CPU."""
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.research.diffpure.cifar10_readout.levels import endpoint, fit


if __name__ == "__main__":
    torch.set_num_threads(4)
    endpoint.run(fit.config())
