"""Post-hoc checks for the L-infinity feasibility constraint and boundary changes."""
from __future__ import annotations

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
from advpur.research.diffpure.mstar_linear.spatial import feasible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="+", choices=["dev", "dev_repeat", "test"])
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one physical GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        for plan in args.plans:
            feasible.run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"), plan)
