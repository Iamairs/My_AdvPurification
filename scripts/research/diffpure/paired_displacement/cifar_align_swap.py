"""Offline-only. Swap clean reconstructions and input responses, never used for inference."""

import gzip
import json
import sys
import torch

from cifar_align_score import (
    c,
    SPECS,
    DOC,
    f,
    prepare,
    pilot,
    independent,
    generate,
    read,
    ds,
    cr,
    record,
)


def swaps(views, clean, name, delta):
    before, after = name + "_new", name + "_fix"
    old = views[before]
    new = views[after]
    bias = clean[after] - clean[before]
    resp = (new - clean[after]) - (old - clean[before])
    den = delta.square().flatten(1).sum(1)
    if not torch.all(den > 0):
        raise ValueError("Nonzero errors required in this cohort")
    proj = (delta * resp).flatten(1).sum(1) / den
    parallel = proj[:, None, None, None] * delta
    shifted = parallel.roll((16, 16), (2, 3))
    # Fix either clean distortion or response. The remaining counterfactuals change
    # only the extra projection of the response, or a spatially shifted control.
    yield "bias", old + bias
    yield "response", old + resp
    yield "remove", new - parallel
    yield "insert", old + parallel
    yield "shift_remove", new - shifted
    yield "shift_insert", old + shifted


@torch.no_grad()
def run(case):
    if case not in ("audit", "audit_repeat"):
        raise ValueError("Only the second cohort is used")
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    noise, meta = independent(info, z)
    protocol, scores = read(DOC / f"{case}.json.gz")
    assert protocol["images"] == info["images"] and protocol["field"] == info["field"]
    assert protocol["alignment"]["independent"] == meta
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        views = generate(pur, pack, z, obs, noise, info["sigma_top"])
        if not i:
            x = pack["raw"]
            clean = views
            continue
        out = {}
        for name in f.METHODS:
            for tag in ("new", "fix"):
                key = name + "_" + tag
                pred = torch.cat([net(piece).argmax(1) for piece in views[key].split(c.BATCH)])
                assert pred.tolist() == scores[route]["views"][key]["pred"]
            for tag, image in swaps(views, clean, name, pack["raw"] - x):
                row = record(image.clamp(0, 1), x, nets, y, True)
                row["clip_pct"] = (100 * ((image < 0) | (image > 1)).float().mean((1, 2, 3))).tolist()
                out[name + "_" + tag] = row
        print(case, route, "verified", flush=True)
        results[route] = out
    content = json.dumps(
        dict(images=info["images"], field=info["field"], routes=results),
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    (DOC / f"{case}_offline.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(401010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or ("audit", "audit_repeat"):
            run(case)
