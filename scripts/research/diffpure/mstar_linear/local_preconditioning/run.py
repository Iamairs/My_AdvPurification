"""Explicit entry points for the local preconditioning experiments."""
import argparse
import gc
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[5]/"src"))
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["diagnose", "train"])
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--until", type=int, help="Stop training at this iteration for a development check")
    ns = parser.parse_args()
    cfg = p.configuration()
    device = p.device()
    data = p.development(cfg)
    if ns.stage == "diagnose":
        from advpur.research.diffpure.mstar_linear.local_preconditioning.diagnose import diagnose
        diagnose(cfg, data, device)
    if ns.stage == "train":
        from advpur.research.diffpure.mstar_linear.local_preconditioning.fit import train
        torch.use_deterministic_algorithms(True)
        for method in ns.methods or cfg["local_preconditioning"]["train_methods"]:
            train(cfg, data, device, method, until=ns.until)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
