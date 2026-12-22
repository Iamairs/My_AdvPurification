"""Compare the differentiable inference path with stored validation observations."""

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_report import LOGITS
from adaptive_select import noise, noise_stream
from nine_compare import models, settings
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.nine import GridPurifier


def build(nets, meta, name, suffix=""):
    tex, clf, other, gates, spatial, prior = nets
    rule = meta["rules"][name]
    cue, layout, _ = rule
    post = meta["postprocess"]
    gain = post["texture"] if suffix in ("_gain", "_both") else None
    protect = post["protection"] if suffix in ("_protect", "_both") else None
    use_spatial = protect or layout in ("zone", "joint", "guard")
    use_clf = layout not in ("uniform", "zone") or cue in ("single", "two")
    return (
        GridPurifier(
            prior,
            tex,
            meta["lock"],
            rule,
            classifier=clf if use_clf else None,
            spatial=spatial if use_spatial else None,
            cue=gates.get(cue, None),
            second=other if cue == "two" else None,
            gain=gain,
            protection=protect,
            bf16=True,
        )
        .eval()
        .requires_grad_(False)
    )


def main():
    torch.set_num_threads(3)
    cfg = config()
    cfg["nine"].pop("phase")
    lock, _, root = settings(cfg)
    path = cfg["nine"]["path"]
    dest = root / ("smoke" if path == "smoke" else "validation")
    meta = read(dest / "protocol.json")
    _, views, _, ids, info = inputs(cfg, "validation")
    nets, chosen, post = models(cfg, info, lock)
    clf = nets[1]
    n = min(len(meta["ids"]), meta["batch"])
    if (
        list(ids[:n]) != meta["ids"][:n]
        or meta["consistency"] != chosen
        or meta["lock"] != lock
        or meta["postprocess"] != post
        or meta["config"] != cfg
    ):
        raise ValueError("Different inference policy or sample ordering")
    seed = meta["seeds"][0]
    x = views["pgd10"][:n].cuda()
    draws = noise(x, noise_stream(seed), lock["grid"])
    tab = pd.read_csv(dest / f"pred_{seed}.csv")
    obs = tab[tab.view == "pgd10"]
    report = {
        "protocol_sha256": file_hash(dest / "protocol.json"),
        "predictions_sha256": file_hash(dest / f"pred_{seed}.csv"),
        "seed": seed,
        "view": "pgd10",
        "n_replay": n,
        "n_gradient": 1,
        "scope": "classification replay and derivative checks only",
        "checks": {},
    }
    choices = ["attention", "recalibrate", "single", "two"]
    if path != "original":
        choices.extend(["uniform", "flat", "rotate", "guard", "zone", "single_both"])
    for method in choices:
        name = method.removesuffix("_both")
        net = build(nets, meta, name, method[len(name) :])
        check = {}
        with torch.no_grad():
            z = net(x, draws)
            logits = clf(z).cpu().numpy()
            expected = obs[obs.method == method].set_index("sample").loc[list(ids[:n])]
            np.testing.assert_allclose(logits, expected[LOGITS], rtol=1e-6, atol=1e-6)
            check["max_abs_logit_error"] = float(
                np.abs(logits - expected[LOGITS].values).max()
            )
            f = existing_image(dest, seed, "pgd10", method)
            if f is not None:
                ref = torch.from_numpy(np.load(f, allow_pickle=False)[:n]).cuda()
                torch.testing.assert_close(z, ref, rtol=0, atol=0)
                check["max_abs_pixel_error"] = float((z - ref).abs().max())
        net.bf16 = False
        u = x[:1].clone().requires_grad_(True)
        z, maps = net(u, [r[:1] for r in draws], return_maps=True)
        grad = torch.autograd.grad(clf(z).square().mean(), (u, maps["T"], maps["gate"]))
        for key, g in zip(("input", "release", "gate"), grad, strict=True):
            if not g.isfinite().all() or g.abs().max() == 0:
                raise ValueError(f"Invalid {key} derivative for {method}")
            check[f"{key}_grad_norm"] = float(g.norm())
        print(method, check, flush=True)
        report["checks"][method] = check
    record(dest / "replay.json", report)


if __name__ == "__main__":
    main()
