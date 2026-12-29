"""Inspect cached inputs on CPU or evaluate the first-prediction contrasts on one GPU."""
import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.cross_attack import first, protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    cfg = resources.configuration()
    if args.inspect:
        protocol.inspect(cfg)
        sys.exit(0)
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one physical GPU")
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        first.run(protocol.load(cfg), torch.device("cuda:0"), dict(**policy,attention="math"))
        print("peak MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)
