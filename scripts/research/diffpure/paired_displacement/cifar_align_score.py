"""Paired local fidelity tests. Input-only views are frozen before labels are read."""

import gzip
import json
import sys
import torch

from cifar_align_collect import c, SPECS, DOC
from cifar_refine_score import prepare, comparison, pilot, record, response, read, ds, cr, f, m
from advpur.research.diffpure.paired_displacement import cifar_align as local

SHIFT = (16, 16)
OTHER = ("raw", "single", "mean", "anchor", "core", "one_noise", "core_fix")


def independent(info, z):
    seed = info["seed"] + 1000000
    noise = ds.mp.field(z.cpu(), seed, z.device)
    digest = ds.resources.tensor_digest([noise])
    assert digest != info["field"]
    return noise.to(z.device), dict(seed=seed, field=digest)


def generate(pur, pack, z, obs, independent_noise, sigma):
    def predict(q):
        return torch.cat([f.observe(pur, part) for part in q.split(c.BATCH)])

    a, b = pack["raw"], obs["anchor"]
    s, views, parts = comparison(pack, z, obs, sigma)
    views = {
        k: v for k, v in views.items() if k in ("raw", "single", "mean", *f.METHODS) or k.endswith("_new")
    }
    views.update(anchor=b, core=s["core"].clamp(0, 1))
    # One-call sanity control. Neither the trajectory nor its half-difference is used here.
    views["one_noise"] = (b + m.match(independent_noise, (a - b) / 3)).clamp(0, 1)
    views["core_fix"] = local.align(views["core"], b, predict(views["core"]))
    for name in f.METHODS:
        base, d = parts[name]
        old, q = views[name], views[name + "_new"]
        bare = base.clamp(0, 1)
        random = (base + m.match(independent_noise, d)).clamp(0, 1)
        offset, contrast = local.correction(q, b, predict(q))
        step = offset + contrast
        final = (q + step).clamp(0, 1)
        updated = views["core_fix"] if name == "variance" else local.align(bare, b, predict(bare))
        controls = dict(
            fix=final,
            half=(q + 0.5 * step).clamp(0, 1),
            low=(q + offset).clamp(0, 1),
            raw=local.align(q, a, q),
            shift=(q + step.roll(SHIFT, (2, 3))).clamp(0, 1),
            bare=bare,
            bare_fix=updated,
            noise=random,
            noise_fix=local.align(random, b, predict(random)),
            old_fix=local.align(old, b, predict(old)),
            mix=(0.5 * (q + b)).clamp(0, 1),
        )
        for tag, out in controls.items():
            key = name + "_" + tag
            assert key not in views
            views[key] = out
    return views


def direction(q, y, x):
    """Actual change after clipping and its exact decomposition of MSE reduction."""
    change = (y - q) * 255
    target = (x - q) * 255

    def inner(t, u):
        return (t * u).mean((1, 2, 3))

    step = inner(change, change)
    before = inner(target, target)
    after = inner(target - change, target - change)
    useful = inner(change, target)
    gain = 2 * useful - step
    torch.testing.assert_close(gain, before - after, atol=0.0003, rtol=0.00001)

    def ratio(a, b):
        values = a / b.clamp_min(1.0e-14)
        return [
            float(v) if pos else None
            for v, pos in zip(values.tolist(), (b > 1.0e-14).tolist(), strict=True)
        ]

    return dict(
        cos=ratio(useful, (step * before).sqrt()),
        projection=ratio(useful, before),
        energy=step.tolist(),
        twice_dot=(2 * useful).tolist(),
        gain=gain.tolist(),
        better=(after < before).tolist(),
        rms=step.sqrt().tolist(),
    )


def diagnostics(views, x):
    out = {}
    for name in f.METHODS:
        for tag, ref, tgt in [
            ("detail", "bare", "new"),
            ("correction", "new", "fix"),
            ("shift", "new", "shift"),
            ("raw", "new", "raw"),
            ("contrast", "low", "fix"),
            ("detail_fix", "bare_fix", "fix"),
            ("noise", "bare", "noise"),
        ]:
            before = views[name + "_" + ref]
            after = views[name + "_" + tgt]
            out[name + "_" + tag] = direction(before, after, x)
    return out


@torch.no_grad()
def score(case):
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    noise, meta = independent(info, z)
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
    if case in ("dev", "oldfield"):
        prev, old = read(DOC.parent / f"{case}.json.gz")
        assert prev == json.loads(json.dumps(info))
    else:
        prev = ds.cp.read(DOC.parent / "new.json")
        assert set(prev["ids"]) <= set(info["inputs"]["excluded"])
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        views = generate(pur, pack, z, obs, noise, info["sigma_top"])
        if not i:
            assert route == "clean"
            x = pack["raw"]
            clean = views
        rows = {}
        for name, out in views.items():
            extra = (
                name in OTHER
                or name in f.METHODS
                or name.endswith(("_new", "_fix", "_noise", "_bare", "_low"))
            )
            row = record(out, x, nets, y, extra)
            if i:
                row.update(response(out, clean[name], pack["raw"] - x))
            rows[name] = row
        if case in ("dev", "oldfield"):
            for name in ("raw", "core", "single", *f.METHODS, *(k + "_new" for k in f.METHODS)):
                assert rows[name]["pred"] == old[route]["views"][name]["pred"]
        results[route] = dict(views=rows, diagnostic=diagnostics(views, x))
        summary = {
            k: sum(a == b for a, b in zip(info["labels"], v["pred"], strict=True))
            for k, v in rows.items()
            if k in OTHER or k in f.METHODS or k.endswith(("_new", "_fix"))
        }
        print(case, route, summary, flush=True)
    DOC.mkdir(exist_ok=True, parents=True)
    recipe = dict(
        independent=meta, shift=SHIFT, window=local.WINDOW, ridge=local.RIDGE, slope_limit=local.LIMIT
    )
    c.atomic_json(DOC / f"{case}.json", dict(info, alignment=recipe))
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (DOC / f"{case}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(401010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or SPECS:
            score(case)
