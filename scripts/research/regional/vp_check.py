"""Replay the VP inference module and check finite input gradients on real chips."""

import numpy as np
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import get_prior
from adaptive_select import noise_stream
from spatial_anchor import existing_image
from spatial_fit import load_evidence
from study import record
from train import config
from vp_compare import selected
from vp_grid import setup
from vp_select import resources

from advpur.common.artifacts import file_hash
from advpur.research.regional.reverse_vp import draws
from advpur.research.regional.vp_policy import SpatialVP


def main():
    torch.set_num_threads(3)
    cfg = config()
    _, root = setup(cfg)
    r = cfg["vp_compare"]
    tag = r["path"]
    spec = selected(cfg, tag)
    dest = root / tag / "validation"
    meta = read(dest / "protocol.json")
    clf, views, _, ids, info = inputs(cfg, "validation")
    n = min(len(ids), len(meta["ids"]), meta["batch"])
    texture, digest = resources(cfg)
    evidence, shash = load_evidence(cfg)
    prior = get_prior(cfg, spec["model"])
    if (
        list(ids[:n]) != meta["ids"][:n]
        or info["classifier"] != meta["classifier"]
        or spec != meta["lock"]
        or digest != meta["texture"]
        or shash != meta["postprocess"]["net"]
    ):
        raise ValueError("Different VP deployment")
    seed = meta["seeds"][0]
    x = views["pgd10"][:n].cuda()
    randomness = draws(x, meta["steps"], *noise_stream(seed))
    report = {
        "protocol_sha256": file_hash(dest / "protocol.json"),
        "seed": seed,
        "view": "pgd10",
        "n_replay": n,
        "n_gradient": 1,
        "scope": "input differentiation only; no attack optimization",
        "checks": {},
    }
    for layout in ["uniform", "attention", "guard", "zone"]:
        use = layout in ("guard", "zone")
        net = (
            SpatialVP(
                prior,
                texture,
                spec,
                layout,
                classifier=clf if layout in ("attention", "guard") else None,
                evidence=evidence if use else None,
                bf16=True,
            )
            .eval()
            .requires_grad_(False)
        )
        result = {}
        stored = existing_image(dest, seed, "pgd10", layout)
        if stored is not None:
            with torch.no_grad():
                z = net(x, randomness)
                ref = torch.from_numpy(np.load(stored, allow_pickle=False)[:n]).cuda()
                torch.testing.assert_close(z, ref, rtol=0, atol=0)
                result["max_abs_pixel_replay_error"] = float((z - ref).abs().max())
        net.bf16 = False
        a = x[:1].detach().clone().requires_grad_(True)
        path = (randomness[0][:1], randomness[1][:, :1])
        y, maps = net(a, path, return_maps=True)
        u = clf(y).square().mean()
        gx, gt = torch.autograd.grad(u, [a, maps["T"]])
        if not all(v.isfinite().all() and v.abs().max() > 0 for v in (gx, gt)):
            raise ValueError("Nonfinite or flat derivatives")
        result.update(gradient=float(gx.norm()), time_gradient=float(gt.norm()))
        print(layout, result, flush=True)
        report["checks"][layout] = result
    record(dest / "replay.json", report)


if __name__ == "__main__":
    main()
