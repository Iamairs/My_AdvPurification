"""Compare the frozen published forward on an identical random stream. No copied upstream source."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import subprocess
import sys

import torch
from torch import nn
import yaml

from ...common.artifacts import atomic_json
from ...common.config import ROOT, resolve_path
from . import resources as r, sampler


def upstream():
    spec = r.plan()["official"]
    src = resolve_path(spec["source"])
    if subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip() != spec["commit"]:
        raise ValueError("Use the registered MimicDiffusion commit")
    for path, expected in {
        "purification.py": "ed62328c2d93336baaa1025603733e0a8df5f2bd1fbc57fe4ee409cd028384f4",
        "utils.py": "6237494c9fa0f82625abcc0790d0b916c06fffacd3c8858188cc4f3b652ee93d",
    }.items():
        if hashlib.sha256((src / path).read_text(encoding="utf-8").encode()).hexdigest() != expected:
            raise ValueError("Published source was modified")
    for path in (src / "score_sde/models").glob("*.py"):
        local = ROOT / "third_party/diffpure/score_sde/models" / path.name
        if path.read_text(encoding="utf-8") != local.read_text(encoding="utf-8"):
            raise ValueError("Model sources differ: " + path.name)
    a, b = (yaml.safe_load(path.read_text(encoding="utf-8")) for path in
            (src / "diffusion_configs/cifar10.yml", ROOT / "third_party/diffpure/configs/cifar10.yml"))
    if any(a[k] != b[k] for k in ("data", "model")):
        raise ValueError("NCSN++ architecture changed")
    sys.path.insert(0, str(src))
    try:
        mod = importlib.import_module("purification")
        if any(resolve_path(sys.modules[k].__file__).parent != src for k in ("purification", "utils")):
            raise ValueError("Unexpected upstream module path")
        return mod.PurificationForward_mimic
    finally:
        sys.path.pop(0)


class Epsilon(nn.Module):
    def __init__(self, net, channels):
        super().__init__()
        self.net, self.channels = net, channels

    def forward(self, image, step):
        return self.net(image, step)[:, :self.channels]


@torch.no_grad()
def compare(study, net, sha, device):
    # The same native-sized images, identical model and RNG. No classification in this check.
    source = upstream()
    x = study.images["clean"][:16].to(device)
    original = source(nn.Identity(), Epsilon(net, x.size(1)), [999],
                      [list(range(9, 1000, 10))], "ddpm", False, device).eval()
    ours = sampler.MimicDiffusion(net, x.size(-1), x.size(1))
    states, indices = [], []

    def capture(module, inputs):
        states.append(inputs[0].detach())
        indices.append(int(inputs[1][0]))

    seed = r.plan()["test"]["seed"]
    handle = net.register_forward_pre_hook(capture)
    try:
        torch.manual_seed(seed)
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            ref = original(x)
    finally:
        handle.remove()
    if indices != list(range(999, 0, -10)) or stdout.getvalue().count("the norm is") != 69:
        raise ValueError("Unexpected reference sequence or guidance count")
    diff = []
    handle = net.register_forward_pre_hook(lambda module, inputs:
                                          diff.append((inputs[0] - states[len(diff)]).abs().max()))
    try:
        out = ours(x, seed=seed, raw=True)
    finally:
        handle.remove()
    errors = torch.stack(diff)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=0)
    if errors.max() > 2e-5 or len(errors) != 100:
        raise ValueError("Mismatch in a reverse state")
    result = dict(dataset=study.dataset, prior=sha, source=r.plan()["official"]["commit"], seed=seed,
                  n=len(x), shape=list(x.shape[1:]), guided_steps=69, states=len(errors),
                  max_state_error=float(errors.max()), max_image_error=float((out-ref).abs().max()),
                  raw_sha256=r.digest([out]), reference_sha256=r.digest([ref]))
    atomic_json(r.DOC / study.dataset / "parity.json", result)
    print("reference comparison", result, flush=True)
