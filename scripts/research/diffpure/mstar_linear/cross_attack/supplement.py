"""Additional paired diagnostics, after recording the 20 main outcomes. Runs on one card."""
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT/"src"))
from advpur.common.artifacts import seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.cross_attack import extension, protocol


if __name__ == "__main__":
    if torch.cuda.device_count()!=1:
        raise SystemExit("Expose one physical GPU only")
    torch.set_num_threads(3)
    cfg=resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        extension.run(protocol.load(cfg),torch.device("cuda:0"),dict(**policy,attention="math"))
        print("peak MiB",round(torch.cuda.max_memory_allocated()/2**20))
