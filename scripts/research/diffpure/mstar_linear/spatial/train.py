"""Fit four time-shared corrections in sequence or check the full chain on one validation example."""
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
from advpur.common.artifacts import atomic_json, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import inference, resources
from advpur.research.diffpure.mstar_linear.spatial import fit, protocol as proto, reverse as rev


def check(cfg, device, arithmetic, trained):
    splits, identity = proto.development(cfg)
    calibration, local = fit.local_record(cfg, identity)
    shared, classifier = inference.load_trained("shared", device)
    pur = shared.purifier
    spec = fit.settings(pur, identity, local, arithmetic)
    data = splits["dev"]
    x = data.observed[:1].to(device)
    z = torch.randn(x.shape, device=device, generator=torch.Generator(device=device).manual_seed(35012))
    refs = [v[:1].to(device) for v in proto.fields(data.clean, "dev", device)]
    tests = {}
    for method in (rev.METHODS if trained else ("joint",)):
        if trained:
            update = fit.load_update(proto.root(cfg), spec, method, device)
        else:
            update = rev.Update().to(device)
        net = rev.Purifier(pur, update, method, identity["training_gain"], calibration).to(device)
        net.eval().requires_grad_(False)
        inp = x.detach().requires_grad_()
        out = net(inp, field=z, references=refs)
        gradient = torch.autograd.grad(classifier(out)[0, 0], inp)[0]
        if not gradient.isfinite().all() or not gradient.norm() > 0 or torch.equal(out, x):
            raise ValueError("Expected a nonzero input gradient and changed pixels")
        with torch.no_grad():
            checked = net(x, field=z, references=refs)
            torch.testing.assert_close(out.detach(), checked, rtol=0, atol=2e-6)
            plain = rev.trajectory(pur, None, net.board, x, z, None)
            previous = shared.purifier.noise_steps
            try:
                pur.noise_steps = rev.LEVEL
                baseline = shared.generate(x, z)
            finally:
                pur.noise_steps = previous
            torch.testing.assert_close(plain, baseline, rtol=0, atol=2e-6)
            diff = (plain-checked).abs().max().item()
            if trained and not diff > 0 or not trained and diff > 1.e-5:
                raise ValueError("Unexpected difference against the unmodified DDIM")
            tests[method] = dict(input_grad_norm=float(gradient.norm()), max_change=float((checked-x).abs().max()),
                                 max_vs_reference=float((plain-baseline).abs().max()), max_vs_old=diff,
                                 max_gradient_path_diff=float((out.detach()-checked).abs().max()))
        print(method, tests[method], flush=True)
    if trained:
        atomic_json(proto.RESULTS/"smoke.json", dict(scope="gradient_smoke_only", id=data.ids[0],
                    arithmetic=arithmetic, comparisons=tests, seed=35012))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("initial", "trained"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one physical GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        arithmetic = dict(**policy, attention="math")
        device = torch.device("cuda:0")
        if args.check:
            check(cfg, device, arithmetic, args.check == "trained")
        else:
            fit.run(cfg, device, arithmetic)
