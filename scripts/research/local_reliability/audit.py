"""检查真实线性包上可微的单次路径和冻结读者，未生成新攻击。"""
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear.local_preconditioning.model import Denoiser
from advpur.research.local_reliability import protocol as p, sampler as s, refinement as f
from scripts.research.local_reliability.report import Table


def audit():
    dev = p.base.device()
    cfg, data, chips, groups, _, _ = p.input_table("pilot")
    reader, _ = p.ev.resources.frozen_reader(cfg, data, dev)
    net, process = p.base.audited(cfg, "direct75_20", dev)
    chain = s.Purifier(net, process).eval()
    tab = Table("pilot")
    seed, key = tab.seed, tab.groups[1]
    record = dict(input_protocol=json_hash(tab.meta), input_sha256=p.dc.digest([groups[key][:1]]),
                  group=key, sample=chips.ids[0], batch=1, seed=seed, results={},
                  code=p.dc.code_hashes(__file__, f.__file__, s.__file__))
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        image = groups[key][:1].to(dev).requires_grad_(True)
        torch.cuda.manual_seed(seed)
        z = torch.randn_like(image)
        for method in ("actual_positive", "single", "local", "positive_confidence", "positive_anchor"):
            if method in tab.plans:
                output = chain(image, z, tab.plans[method])
            else:
                output = f.refine(chain, image, z, method)
            logit = reader(output)
            loss = torch.nn.functional.cross_entropy(logit, chips.labels[:1].to(dev))
            grad = torch.autograd.grad(loss, image)[0]
            if not torch.isfinite(grad).all() or not grad.norm() > 0:
                raise ValueError(f"输入梯度丢失 {method}")
            record["results"][method] = dict(norm=grad.norm().item(), finite=True,
                nonzero=int(grad.count_nonzero()), output=p.dc.digest([output]))
            print(method, record["results"][method], flush=True)
        probe = s.Plan(stage="plain", field="uniform")
        batch = groups[key][:tab.meta["batch"]].to(dev)
        torch.cuda.manual_seed(seed)
        z = torch.randn_like(batch)
        with torch.no_grad():
            out = chain(batch, z, probe)
            old = Denoiser(net, process, {"window": 8}, "direct")
            torch.testing.assert_close(out, old(batch, z, 20), atol=0, rtol=0)
            torch.testing.assert_close(out.cpu(), tab.load("direct20", key)["output"][:len(batch)], atol=0, rtol=0)
            record["baseline_replay"] = dict(batch=len(batch), max_abs=0., original="Denoiser/direct")
    record["peak_allocated_GB"] = round(torch.cuda.max_memory_allocated()/1.e9, 4)
    atomic_json(p.DOC/"results/gradient.json", record)


if __name__ == "__main__":
    audit()
