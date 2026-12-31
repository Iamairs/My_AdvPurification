"""Compare pinned upstream code and the port with identical tensors and RNG."""
import ast
import copy
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.divide_conquer import protocol as p, sampler as dc


def reference():
    # Only load the audited definitions. Disable the embedded mask.png write.
    namespace = dict(torch=torch, F=F, np=np, math=math, transforms=transforms)
    for name in ("utils.py", "purification.py"):
        tree = ast.parse(p.source("Purification", name))
        keep = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                "diff2clf", "clf2diff", "normalize", "get_beta_schedule", "get_ddim_steps",
                "extract", "threshold_percent_area"
            ):
                keep.append(node)
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "data_normalize":
                keep.append(node)
            if isinstance(node, ast.ClassDef) and node.name == "PurificationForward":
                denoise = next(f for f in node.body if getattr(f, "name", "") == "denoise")
                assert "mask.png" in ast.unparse(denoise.body[1])
                del denoise.body[1]
                keep.append(node)
        exec(compile(ast.Module(body=keep, type_ignores=[]), name, "exec"), namespace)
    return namespace["PurificationForward"]


def run_pair(reader, model, grid, x, y, seed):
    # A fresh reader prevents upstream's persistent hooks from affecting our run.
    ref = reference()(copy.deepcopy(reader), model, .2, .1, "WideResNet28-10",
                      False, 3, .9, .15, grid, x.device)
    new = dc.Defense(reader, model, dc.Plan(grid=grid), author_rgb=True)
    with torch.no_grad():
        m = ref.get_mask(((x-.5)*2).clamp(-1, 1))
        delta = int((m != new.mask(x)).sum())
    results = []
    for pipeline in (ref, new):
        torch.cuda.manual_seed(seed)
        z = x.detach().clone().requires_grad_(grid == 10)
        with torch.set_grad_enabled(grid == 10):
            if pipeline is ref:
                image, logits = ref.get_img_logits(z)
            else:
                image = new.purify(z)
                logits = reader(image)
            grad = torch.autograd.grad(F.cross_entropy(logits, y, reduction="sum"), z)[0] if grid == 10 else None
        results.append((image.detach(), logits.detach(), grad, torch.cuda.get_rng_state()))
    a, b = results
    out = dict(grid=grid, n=len(y), calls=len(new.plan.pairs), mask_pixels_different=delta,
               mask_fraction=m.mean().item(), rng_equal=torch.equal(a[3], b[3]),
               max_image=float((a[0]-b[0]).abs().max()), max_logit=float((a[1]-b[1]).abs().max()),
               decisions_equal=torch.equal(a[1].argmax(1), b[1].argmax(1)))
    if grid == 10:
        out.update(max_grad=float((a[2]-b[2]).abs().max()),
                   grad_cosine=float(F.cosine_similarity(a[2].flatten(1), b[2].flatten(1)).mean()))
    print(out, flush=True)
    assert not delta and out["rng_equal"] and out["decisions_equal"]
    torch.testing.assert_close(a[0], b[0], atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(a[1], b[1], atol=3e-4, rtol=1e-5)
    if grid == 10:
        torch.testing.assert_close(a[2], b[2], atol=1.e-4, rtol=2.e-5)
    return out


def main():
    dev, cfg = p.device(), p.settings("cifar10")
    reader, model = p.cifar_models(cfg, dev)
    x, y, ids = p.cifar_data(cfg)
    with evaluation_arithmetic("strict_fp32") as policy:
        with torch.no_grad():
            pred = torch.cat([reader(part.to(dev)).argmax(1).cpu() for part in x.split(64)])
        record = dict(code=p.code_hashes(__file__, dc.__file__, p.__file__), torch=str(torch.__version__),
                      config=cfg, arithmetic=policy, correct=int((pred == y).sum()), test_size=len(x),
                      subset_correct=int((pred[ids] == y[ids]).sum()), input_sha256=p.digest([x[ids], y[ids], ids]),
                      subset_ids=ids[:8].tolist())
        print("WRN-28-10", record["correct"], "/", len(x), record["subset_correct"], "/", len(ids))
        record["comparisons"] = [run_pair(reader, model, grid, x[ids[:8]].to(dev),
                                         y[ids[:8]].to(dev), cfg["seed"]) for grid in (10, 500)]
        atomic_json(p.DOC/"results/parity.json", record)


if __name__ == "__main__":
    main()
