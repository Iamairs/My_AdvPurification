"""Fit the CIFAR-10 clean RGB prior for the single-classifier diagnostic."""
from pathlib import Path
import argparse
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.research.diffpure.cifar10_readout import protocol as p, train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.inspect:
        p.inspect()
    else:
        cfg = p.config()
        train.run(cfg, p.samples(cfg, "train"), p.only_device())
