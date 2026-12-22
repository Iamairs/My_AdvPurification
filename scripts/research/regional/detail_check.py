"""Check per-image inference on real validation observations and a live gradient."""

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import setup
from adaptive_select import noise, noise_stream
from spatial_anchor import locked, reload_images
from spatial_fit import load_evidence
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.bundle import load_bundle
from advpur.research.regional.detail import DetailPurifier, enhance, weights
from advpur.research.regional.routing import attention


def main():
    cfg = config()
    torch.set_num_threads(3)
    s = cfg["detail"]
    root = resolve_path(s["output"]) / "floor/validation"
    meta = read(root / "protocol.json")
    seed = meta["seeds"][0]
    clf, views, _, ids, info = inputs(cfg, "validation")
    arrays, source = reload_images(cfg, "validation", seed, ids)
    net, digest = load_evidence(cfg)
    _, base = setup(cfg)
    _, _, _, _, path, original, floor = locked(cfg, "validation")
    if (
        source["lock"] != floor
        or meta["lock"] != original["lock"]
        or meta["anchor"] != "floor_uniform"
        or meta["lock"]["minimum"] != 90
        or meta["lock"]["floor_sha256"] != floor["selection_sha256"]
        or meta["parent_protocol"] != file_hash(path / "protocol.json")
        or meta["net"] != digest
        or meta["classifier"] != info["classifier"]
        or meta["ids"] != list(ids)
        or meta["settings"] != s
    ):
        raise ValueError("Different validation calibration")
    pur = load_bundle(
        base / "inference", device="cuda", layout="uniform", floor=90, bf16=True
    )
    n = meta["batch"]
    x = views["pgd10"][:n].cuda()
    z = arrays["pgd10"][:n].cuda()
    draws = noise(x, noise_stream(seed), pur.grid)
    pred = root / f"pred_{seed}.csv"
    table = pd.read_csv(pred)
    obs = table[table.view == "pgd10"].set_index(["method", "sample"])
    stat = {
        "seed": seed,
        "batch": n,
        "protocol": file_hash(root / "protocol.json"),
        "pred": file_hash(pred),
        "checks": {},
        "role": "single observation and gradient smoke",
    }
    with torch.no_grad():
        fields = weights(x, net(x), attention(clf, x))
    for name in ["joint", "focus"]:
        pur.bf16 = True
        model = (
            DetailPurifier(pur, net, name, clf, s["gain"]).eval().requires_grad_(False)
        )
        with torch.no_grad():
            value = model(x, draws)
            expected = enhance(z, fields[name], s["gain"])
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
            np.testing.assert_array_equal(
                clf(value).argmax(1).cpu().numpy(),
                obs.loc[name].loc[list(ids[:n])].pred.values,
            )
        pur.bf16 = False
        image = x[:1].clone().requires_grad_(True)
        out = model(image, [u[:1] for u in draws])
        grad = torch.autograd.grad(clf(out).square().mean(), image)[0]
        if not grad.isfinite().all() or grad.norm() <= 0:
            raise ValueError("Broken gradient")
        stat["checks"][name] = {
            "input_gradient": float(grad.norm()),
            "max_pixel_error": float((value - expected).abs().max()),
        }
        print(name, stat["checks"][name], flush=True)
    record(root.parent / "replay.json", stat)


if __name__ == "__main__":
    main()
