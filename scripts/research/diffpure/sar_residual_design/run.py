"""Run one bounded linear MSTAR study stage using one selected CUDA device."""

import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from advpur.common.artifacts import seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.sar_residual_design import (
    ablate, cache, cohort, compare, intervene, protocol, readers, report, screen, strong_pair, train, verify,
)


def main():
    stages = dict(screen=screen.run, cache=cache.run, sweep=train.sweep, ablate=ablate.run,
                  heads=readers.fit, audit=cohort.audit, verify=verify.run, compare=compare.run,
                  finish=verify.finish, report=report.summarize, intervene=intervene.run,
                  strong_pair=strong_pair.run, followup=followup)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    cfg, plan, root = protocol.setup()
    if args.stage == "audit":
        return cohort.audit(cfg, plan)
    if args.stage == "report":
        return report.summarize(root)
    torch.set_num_threads(3)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        device = protocol.only_device()
        seed_everything(plan["network_seed"])
        stages[args.stage](cfg, plan, root, device)
        print("peak allocated MiB", torch.cuda.max_memory_allocated() // 2**20)


def followup(cfg, plan, root, device):
    intervene.run(cfg, plan, root, device)
    torch.cuda.empty_cache()
    strong_pair.run(cfg, plan, root, device)


if __name__ == "__main__":
    main()
