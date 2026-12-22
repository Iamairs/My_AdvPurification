"""Single-batch checks for matched DDIM, texture adjustment and input gradients."""

import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from cross_compare import enhanced, policy
from cross_inputs import setup, verified
from study import record
from train import config

from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import priorities, times
from advpur.research.regional.protection import ProtectedPurifier


def main():
    torch.set_num_threads(3)
    cfg = config()
    _, root = setup(cfg)
    base, net, spec = policy(cfg)
    lock = spec["lock"]
    clf, views, _, meta = verified(cfg, "mobilenet_v1")
    if read(root / "identity_mobilenet_v1.json")["ids"] != meta["ids"]:
        raise ValueError("Changed inputs")
    defense = (
        ProtectedPurifier(base, net, spec["protection"]).eval().requires_grad_(False)
    )
    grid = lock["grid"]
    x = views["pgd"][:1].cuda().requires_grad_()
    draws = noise(x, noise_stream(9528), grid)
    v = defense(x, draws)
    grad = torch.autograd.grad(clf(v).square().mean(), x)[0]
    if not grad.isfinite().all() or grad.norm() <= 0:
        raise ValueError("Invalid gradient")
    _, out = adaptive_setup(cfg)
    with torch.no_grad():
        g = base.evidence(x)[0]["texture"]
        fields = priorities(x, base.classifier)
        t = times(g, fields["uniform"], lock["high"], grid[0], floor=lock["floor"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = sample(base.prior, x, t, grid, draws, lock["eta"])
        spatial = net(x)
        outputs = dict(enhanced(z, x, spatial, spec))
        torch.testing.assert_close(v, outputs["_protect"], rtol=0, atol=0)
        if not all(
            r.isfinite().all() and r.min() >= 0 and r.max() <= 1
            for r in outputs.values()
        ):
            raise ValueError("Invalid pixels")
        chk = {
            "id": meta["ids"][0],
            "seed": 9528,
            "net": spec["net"],
            "grad_norm": float(grad.norm()),
            "max_error": float((v - outputs["_protect"]).abs().max()),
            "scope": "smoke only",
            "reference": str(out / "floor/selection.json"),
        }
        record(root / "check.json", chk)
        print(chk)


if __name__ == "__main__":
    main()
