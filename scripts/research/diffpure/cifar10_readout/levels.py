"""Run the pretrained VP experiment serially on exactly one visible CUDA device."""
import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.common.artifacts import seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.cifar10_readout import protocol as p
from advpur.research.diffpure.cifar10_readout.levels import fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "evaluate", "direction"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    cfg = fit.config()
    device = p.only_device()
    seed_everything(cfg["cifar_readout"]["attack_seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        policy = dict(**arithmetic, attention="math")
        if args.stage == "fit":
            fit.run(cfg, device, policy)
        elif args.stage == "direction":
            from advpur.research.diffpure.cifar10_readout.levels import direction
            direction.run(cfg, device, policy)
        else:
            from advpur.research.diffpure.cifar10_readout.levels import evaluate
            evaluate.run(cfg, device, policy)
