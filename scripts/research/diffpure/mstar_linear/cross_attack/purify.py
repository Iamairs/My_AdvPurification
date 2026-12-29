"""Serial full 20-step verification. No new training, adversarial generation or attack gradients."""
import argparse
import gc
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
from advpur.research.diffpure.mstar_linear.cross_attack import protocol, restore


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="+", choices=restore.PHASES)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one physical GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        bundle = protocol.load(cfg)
        for phase in args.phases:
            restore.run(bundle,torch.device("cuda:0"),dict(**policy,attention="math"),phase)
            print("peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
