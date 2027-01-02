"""Replay a registered defense protocol on one physical GPU."""
import argparse
import gc
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.mimicdiffusion import calibration, experiment, resources as r, variants, verify


def process(stage, dataset, device):
    if stage == "heun":
        from advpur.research.mimicdiffusion import native_edm
        if dataset == "cifar10":
            return native_edm.run(device)
        raise ValueError("Native EDM only has a CIFAR-10 prior")
    if stage == "calibrate":
        return calibration.run(dataset, device)
    if stage == "audit":
        return variants.audit(dataset, device)
    if stage == "equations":
        return variants.equations(dataset, device)
    study = r.load(dataset, device)
    print("input check", dataset, study.shape, [k["correct"] for k in study.audit["inputs"].values()], flush=True)
    net, native, sha = r.prior(dataset, device)
    if stage == "parity":
        verify.compare(study, net, sha, device)
    elif stage == "public":
        methods = {"input": None, **experiment.public_methods(dataset)}
        experiment.run(study, net, native, sha, methods, device)
    elif stage == "control":
        experiment.run(study, net, native, sha, variants.controls(dataset), device)
    else:
        raise ValueError(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parity", "public", "control", "audit", "equations", "followup",
                                          "calibrate", "heun", "additional", "report-public", "report"))
    parser.add_argument("--dataset", choices=(*r.DATASETS, "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage in {"report", "report-public"}:
        from advpur.research.mimicdiffusion import report
        for name in r.DATASETS if args.dataset == "both" else [args.dataset]:
            report.summarize(name, full=args.stage == "report", save=args.stage == "report")
        return
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        device = r.rgb.only_device()
        print("device", device, torch.cuda.get_device_name(device), flush=True)
        stages = {"followup": ("audit", "equations", "control"),
                  "additional": ("heun", "calibrate")}.get(args.stage, [args.stage])
        for stage in stages:
            for name in ("cifar10", "mstar") if args.dataset == "both" else [args.dataset]:
                if stage == "heun" and name == "mstar" and (args.stage == "additional" or args.dataset == "both"):
                    continue
                print("start", stage, name, flush=True)
                torch.cuda.reset_peak_memory_stats()
                process(stage, name, device)
                print("peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
