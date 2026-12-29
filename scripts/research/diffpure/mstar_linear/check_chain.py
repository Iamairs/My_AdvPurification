"""One validation image for a gradient and inference consistency smoke test. No attack or scoring."""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.data import make_dataset
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import inference, readout, resources, sampled, specialist

SEED = 524811
ENTROPY = 92027


def check(model, classifier, images, field):
    if any(p.requires_grad for m in (model, classifier) for p in m.parameters()):
        raise ValueError("All model parameters must be frozen")
    x = images.detach().requires_grad_()
    shared = isinstance(model, readout.LinearRestore)
    kwargs = {"noise": field}
    if not shared:
        kwargs["brownian_entropy"] = ENTROPY
    y = model(x, **kwargs)
    scores = classifier(y)
    grad = torch.autograd.grad(scores[0, 0], x)[0]
    if (not grad.isfinite().all() or not 0 < grad.norm() < torch.inf or not y.isfinite().all()
            or y.min() < 0 or y.max() > 1 or torch.equal(y, x) or y.shape != x.shape):
        raise ValueError("Invalid gradient, output shape, pixel range or unchanged image")
    row = dict(max_edit=float((y.detach()-x.detach()).abs().max()), input_gradient_norm=float(grad.norm()),
               shape=list(y.shape), frozen=True, solver="ddim" if shared else model.gradient_mode)
    # Reconstruct the exact no_grad scoring path with the same draw. This is not a gradient approximation.
    with torch.no_grad():
        if shared:
            positive = model.observe(x.detach(), field)[1]
            negative = model.observe(x.detach(), -field)[1]
            restored = model.correct(model.generate(x.detach(), field), .5*(positive+negative))
        else:
            restored = model(x.detach(), **kwargs)
        row["max_diff_vs_scoring"] = float((restored-y.detach()).abs().max())
        torch.testing.assert_close(restored, y.detach(), rtol=0, atol=2e-6)
    return row


def run(device, direct75=False):
    dataset = make_dataset(resources.configuration(), "val")
    image, _, sid = dataset[0]
    x = image[None].to(device)
    field = torch.randn(x.shape, device=device, generator=torch.Generator(device=device).manual_seed(SEED))
    records = [inference.RECORDS/"training.json"]
    if direct75:
        variants = [k for k in inference.SPECIALISTS if k.startswith("direct75_")]
        records.extend(inference.specialist_record(k) for k in variants)
        routes = [(k, key) for k in variants for key in inference.SPECIALISTS[k]]
        filename = "gradient_direct75_specialists_smoke.json"
    else:
        records.append(inference.specialist_record("shared"))
        routes = [(name, None) for name in sampled.MODELS[1:]] + [("shared", key) for key in specialist.DIMS]
        filename = "gradient_smoke.json"
    out = dict(scope="smoke", split="val", n=1, torch=str(torch.__version__), sample_id=sid, seed=SEED,
               brownian_entropy=ENTROPY, logit=0, models={}, code=file_hash(__file__),
               records={p.name: file_hash(p) for p in records})
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        out["arithmetic"] = dict(**policy, attention="math")
        for name, key in routes:
            if key is None:
                tag = name
                model, classifier = inference.load_trained(name, device)
            else:
                tag = f"{name}/{key}" if direct75 else key
                model, classifier = inference.load_specialist(key, device, name=name)
            out["models"][tag] = check(model, classifier, x, field)
            print(tag, out["models"][tag], flush=True)
            del model, classifier
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(inference.RECORDS/filename, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct75", action="store_true", help="Only check the four VGG/ViT direct75 guides")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one GPU via CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(3)
    run(torch.device("cuda:0"), args.direct75)
