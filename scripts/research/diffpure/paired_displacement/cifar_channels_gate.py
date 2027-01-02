"""Sign reversal experiment in a frozen reader, separated from image generation."""

import gzip
import json
import sys
import torch
from torch.nn.functional import cosine_similarity
from cifar_channels_swap import DOC, SPECS, CASES, prepare, pilot, comparison, ds, c, late
from cifar_channels_features import norms

AXES = (2, 3)


def gate(a, b):
    """Exact sign-even gain at a scalar ReLU with centre a and excursion ±b."""
    return 0.5 * (b.abs() - a.abs()).relu()


def parity(plus, minus, zero):
    return 0.5 * (plus + minus) - zero, 0.5 * (plus - minus)


def factors(plus, minus, zero, target):
    """Split the energy of the two sign changes, both spatially and after pooling."""
    even, odd = parity(plus, minus, zero)
    want = target - zero

    def inner(x, y):
        return (x * y).flatten(1).sum(1)

    def ratio(u, v):
        return u / v.clamp_min(1.0e-16)

    def subset(e, o, res):
        e2, o2 = inner(e, e), inner(o, o)
        t2 = inner(res, res)
        return dict(
            share=ratio(e2, e2 + o2),
            even=ratio(e2, t2),
            odd=ratio(o2, t2),
            toward=ratio(inner(e, res), t2),
            lower=ratio(2 * inner(e, res) - e2, t2),
        )

    all_pos = subset(even, odd, want)
    if even.ndim == 4:
        pooled = subset(*(v.mean(AXES) for v in (even, odd, want)))
        all_pos.update({"pooled_" + k: v for k, v in pooled.items()})
    return {k: v.tolist() for k, v in all_pos.items()}


def forward(net, x):
    unit = net.backbone
    v = torch.cat([unit.bn1(unit.conv1(net.normalize(b))) for b in x.split(c.BATCH)])
    act = v.relu()
    early = to_block(net, act)
    deep, logits = late(net, early)
    return dict(pre=v, rect=act, block=early, deep=deep, logits=logits)


def to_block(net, v):
    unit = net.backbone
    return torch.cat([unit.layer1(unit.maxpool(part)) for part in v.split(c.BATCH)])


def measure(v, logits, ref, y):
    true = logits.gather(1, y[:, None]).flatten()
    other = logits.scatter(1, y[:, None], float("-inf")).amax(1)
    return dict(
        pred=logits.argmax(1).tolist(),
        deep=cosine_similarity(v, ref, dim=1).tolist(),
        margin=(true - other).tolist(),
    )


def analyze(net, u, d, truth, y):
    base = u.clamp(0, 1)
    plus, minus = (u + d).clamp(0, 1), (u - d).clamp(0, 1)
    mid = 0.5 * (plus + minus)
    raw = {
        name: forward(net, v)
        for name, v in {"bare": base, "positive": plus, "negative": minus, "center": mid}.items()
    }
    p, n, z = raw["positive"], raw["negative"], raw["center"]
    data = {name: measure(q["deep"], q["logits"], truth["deep"], y) for name, q in raw.items()}
    parts = {
        name: factors(p[name], n[name], z[name], truth[name]) for name in ("pre", "rect", "block", "deep")
    }
    a = (p["pre"] + n["pre"]) * 0.5
    b = (p["pre"] - n["pre"]) * 0.5
    exact = gate(a, b)
    even = (p["rect"] + n["rect"]) * 0.5 - a.relu()
    torch.testing.assert_close(even, exact, atol=2.0e-6, rtol=1.0e-5)
    torch.testing.assert_close(a, z["pre"], atol=1.0e-5, rtol=1.0e-5)
    checks = dict(
        crossed=(exact > 0).float().mean((1, 2, 3)).tolist(),
        pre_gap=(a - z["pre"]).abs().flatten(1).amax(1).tolist(),
        relu_gap=(even - exact).abs().flatten(1).amax(1).tolist(),
        clip_shift=(255 * norms(mid - base) / (base[0].numel() ** 0.5)).tolist(),
    )
    for k in ("rect", "block"):
        e, o = parity(p[k], n[k], z[k])
        for tag, h in {
            "even": z[k] + e,
            "odd_p": z[k] + o,
            "odd_n": z[k] - o,
            "positive_odd_p": (z[k] + o).relu(),
            "positive_odd_n": (z[k] - o).relu(),
        }.items():
            v, l = late(net, to_block(net, h) if k == "rect" else h)
            data[k + "_" + tag] = measure(v, l, truth["deep"], y)
    return dict(views=data, parts=parts, checks=checks)


@torch.no_grad()
def run(case):
    if case not in CASES:
        raise ValueError(case)
    info, get, pur, net, z = prepare(case, ds.cp.only_device(), specs=SPECS)
    old = json.loads(gzip.decompress((DOC / f"{case}_swap.json.gz").read_bytes()))
    assert info["images"] == old["images"] and info["field"] == old["field"]
    y = torch.tensor(info["labels"], device=z.device)
    truth = forward(net, get(0)["raw"])
    out = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        _, _, parts = comparison(pack, z, obs, info["sigma_top"])
        rows = {}
        for name, (u, d) in parts.items():
            rows[name] = analyze(net, u, d, truth, y)
            for tag, key in {"bare": "000", "positive": "111", "negative": "reverse"}.items():
                a = rows[name]["views"][tag]
                ref = old["results"][route][name][key]
                assert a["pred"] == ref["pred"]
                torch.testing.assert_close(
                    torch.tensor(a["deep"]), torch.tensor(ref["deep"]), rtol=0, atol=2.0e-6
                )
        out[route] = rows
        print(case, route, "three image endpoints checked", flush=True)
    obj = dict(images=info["images"], field=info["field"], results=out)
    (DOC / f"{case}_gate.json.gz").write_bytes(
        gzip.compress(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0)
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            run(case)
