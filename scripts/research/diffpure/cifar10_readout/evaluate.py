"""Run the one-classifier CIFAR-10 controls sequentially on one visible GPU."""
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
from advpur.research.diffpure.cifar10_readout import evaluate, prior, protocol as p


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", choices=prior.NAMES, nargs="+", default=prior.NAMES)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cfg = p.config()
    device = p.only_device()
    seed_everything(cfg["cifar_readout"]["attack_seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        evaluate.run(cfg, device, dict(**policy, attention="math"), args.prior)
