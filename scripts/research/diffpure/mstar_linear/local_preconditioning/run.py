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
    parser.add_argument("stage", choices=["diagnose", "train", "evaluate", "external", "check",
                                          "steps", "adaptive", "oracle", "probes", "regions", "contrast"])
    parser.add_argument("--batches", type=int, default=20, help="Number of 10-image matched adaptive batches")
    parser.add_argument("--external-root", type=Path, help="Root containing HRSID/coco and SSDD/coco")
    parser.add_argument("--split", choices=["pilot", "val", "test"], default="pilot")
    parser.add_argument("--levels", nargs="+", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--until", type=int, help="Stop training at this iteration for a development check")
    ns = parser.parse_args()
    cfg = p.configuration()
    device = p.device()
    data = p.development(cfg)
    if ns.stage == "contrast":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import contrast
        contrast.run(cfg, data, device)
    if ns.stage == "regions":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import regions
        if ns.external_root is None:
            parser.error("--external-root is required")
        regions.transfers(cfg, data, device, ns.external_root)
    if ns.stage == "probes":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import probes
        probes.run(cfg, data, device)
    if ns.stage == "oracle":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import oracle
        oracle.run(cfg, data, device)
    if ns.stage == "adaptive":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import adaptive
        adaptive.run(cfg, data, device, ns.methods or ["direct", "paired"], batches=ns.batches)
    if ns.stage == "steps":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import structure, model
        structure.run(cfg, data, device, ns.methods or model.METHODS)
    if ns.stage == "check":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import check, model
        check.run(cfg, data, device, ns.methods or model.METHODS)
    if ns.stage == "diagnose":
        from advpur.research.diffpure.mstar_linear.local_preconditioning.diagnose import diagnose
        diagnose(cfg, data, device)
    if ns.stage == "train":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import controls
        from advpur.research.diffpure.mstar_linear.local_preconditioning.fit import train
        torch.use_deterministic_algorithms(True)
        for method in ns.methods or cfg["local_preconditioning"]["train_methods"]:
            if method in controls.BASELINES:
                if ns.until:
                    parser.error("Extra baselines use the complete budget")
                controls.train(cfg, data, device, method)
            else:
                train(cfg, data, device, method, until=ns.until)
            gc.collect()
            torch.cuda.empty_cache()
    if ns.stage == "evaluate":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import evaluate as ev
        opts = cfg["local_preconditioning"]
        ev.run(cfg, data, device, ns.split, ns.methods or ev.METHODS,
               ns.levels or [opts["level"]], seed=ns.seed)
    if ns.stage == "external":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import external
        if ns.external_root is None:
            parser.error("--external-root is required")
        for level in ns.levels or [cfg["local_preconditioning"]["level"]]:
            external.run(cfg, data, device, ns.external_root, ns.methods or ["raw", "direct", "paired"], level)


if __name__ == "__main__":
    main()
