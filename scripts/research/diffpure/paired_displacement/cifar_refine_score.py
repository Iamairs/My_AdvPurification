"""Score baseline, refined and control images on identical cached paths."""

import gzip, json, sys
from cifar_refine_collect import c, DOC, SPECS
from cifar_texture_screen import tr
from cifar_texture_transfer import assess, response
from summarize import read
from advpur.research.diffpure.paired_displacement import cifar_refine as f, cifar_readers as cr
from cifar_texture_collect import torch, ds, rgb, m
from observe import json_hash

OUT = ds.TEMP / "refine_v1"
PROPOSED = ("variance", "adaptive", "middle")
BASELINE = ("raw", "single", "negative", "mean", "variance", "adaptive", "middle", "first", "first_stats")
REFINED = tuple(f"{k}_new" for k in PROPOSED)
EXTRA = (
    "anchor",
    "core",
    "adaptive_base",
    "middle_base",
    "adaptive_flat",
    "middle_as_first",
    "middle_direct",
    "simple",
    "variance_lean",
    "adaptive_lean",
    "middle_lean",
    "middle_flat",
    "variance_half",
    "adaptive_swap",
)
OTHER = BASELINE + REFINED + EXTRA


def prepare(case, device, *, specs=SPECS):
    info, get = c.load(case, device)
    cfg, make, net, meta = ds.prepare("cifar10", device)
    pur = make(100)
    assert info["network"] == meta
    offset, seed, guided = specs[case]
    assert info["level"] == 100 and info["schedule"] == rgb.grid(pur)
    assert info["seed"] == seed and info["guided"] == guided and info["batch"] == 100
    assert len(info["inputs"].get("excluded", [])) == offset
    assert info["steps"] == list(c.STEPS)
    z = ds.mp.field(get(0)["raw"].cpu(), info["seed"], device)
    assert ds.resources.tensor_digest([z]) == info["field"]
    info = dict(
        info,
        extra_readers=cr.metadata(),
        probe_level=f.LEVEL,
        probe_step=f.STEP,
        sigma_probe=f.sigma(pur, f.LEVEL),
        sigma_top=f.sigma(pur, 99),
    )
    return info, get, pur, net, z.to(device)


def pilot(pur, pack, z, info, i):
    a = pack["raw"]
    path = OUT / info["case"] / f"{i}.pt"
    token = dict(protocol=json_hash(info), image=info["routes"][i])
    if not path.with_suffix(".json").exists():
        bank = [f.probe(pur, x, t) for x, t in zip(a.split(100), z.split(100), strict=True)]
        ds.mp.stamped_save(path, {k: torch.cat([row[k] for row in bank]).cpu() for k in bank[0]}, token)
    return {k: x.to(a.device) for k, x in ds.mp.cached(path, token).items()}


def build(pack, z, obs, sigma_top):
    a = pack["raw"]
    p, n = pack["p20"], pack["n20"]
    mid = tr.center(pack, 10)
    s = f.parts(a, z, p, n, mid, obs, sigma_top)
    return s, dict(
        raw=a, **rgb.combine(p, n, mid), first=tr.cross(pack, 1, 20), first_stats=tr.cross(pack, 1, 1)
    )


def components(a, s):
    return {name: f.components(a, s, name) for name in PROPOSED}


def comparison(pack, z, obs, sigma_top):
    s, base = build(pack, z, obs, sigma_top)
    a = pack["raw"]
    parts = components(a, s)
    views = {**base}
    for name, (u, d) in parts.items():
        views[f"{name}_new"] = (u + d).clamp(0, 1)
    return s, views, parts


def aux(pack, z, obs, s, parts):
    a = pack["raw"]
    M = s["mean"]
    h = s["h"]
    b = obs["anchor"]
    core = s["core"]
    amp = s["amp"]
    temporal = parts["middle"][1]
    direct = parts["adaptive"][0]
    var = parts["variance"][1]
    moved = (16, 16)
    yield "anchor", b
    yield "core", core
    yield "simple", b + 0.15 * (M - a)
    yield "adaptive_base", direct
    yield "middle_base", parts["middle"][0]
    yield "adaptive_flat", direct + 0.25 * amp * f.unit(s["contrast"])
    yield "adaptive_equal", direct + m.match(amp * f.unit(s["contrast"]), parts["adaptive"][1])
    yield "adaptive_one", core + parts["adaptive"][1]
    yield "adaptive_step", direct + var
    yield "adaptive_swap", m.shrink(pack["n20"], pack["p20"])
    yield "variance_lean", m.project(M + 0.15 * (M - a), s["smooth"], s["power"] + 0.5 * s["lost"])
    yield "adaptive_lean", M + 0.15 * (M - a) + parts["adaptive"][1]
    yield "middle_lean", m.project(1.5 * s["mid"] - 0.5 * M, s["smooth"], s["total"])
    yield "variance_half", m.project(M, s["smooth"], s["power"] + 0.5 * s["lost"])
    yield "variance_regain", m.project(core, s["mu"], s["U"] + 0.04 * s["lost"])
    yield "variance_no_orth", core + 0.20 * amp * f.unit(s["contrast"])
    yield "variance_flat", core + m.match(f.unit(s["contrast"], core), var)
    yield "variance_anchor", b + 0.20 * amp * f.unit(s["contrast"], b)
    simple = b + 0.15 * (M - a)
    yield "variance_fixed", simple + 0.20 * amp * f.unit(s["contrast"], simple)
    g = s["alpha"].mean((1, 2, 3), keepdim=True)
    uniform = b + g * (M - a)
    yield "variance_uniform", uniform + 0.20 * amp * f.unit(s["contrast"], uniform)
    yield "adaptive_fixed", simple + 0.15 * (simple - a) + parts["adaptive"][1]
    yield "middle_flat", m.project(2 * s["mid"] - M, s["smooth"], s["total"])
    yield "middle_direct", f.timing(s, s["mid"]) + temporal
    yield "middle_as_first", f.timing(s, tr.center(pack, 1)) + temporal
    yield "middle_as_end", f.timing(s, M) + temporal
    yield "middle_no_stats", f.timing(s, 2 * s["mid"] - M, stat=0.0) + temporal
    yield "middle_full_stats", f.timing(s, 2 * s["mid"] - M, stat=1.0) + temporal
    yield "middle_core", core + temporal
    yield "middle_anchor", f.timing(
        dict(s, core=b, mu=m.moments(b)[0], U=m.moments(b)[1]), 2 * s["mid"] - M
    ) + temporal
    yield "middle_fixed", f.timing(
        dict(s, core=simple, mu=m.moments(simple)[0], U=m.moments(simple)[1]), 2 * s["mid"] - M
    ) + temporal
    yield "middle_no_blend", 0.5 * (core + 2 * s["mid"] - M) + temporal
    yield "middle_moved_time", f.timing(s, s["mid"] + (s["mid"] - M).roll(moved, (2, 3))) + temporal
    high = h - f.avg(h, 3)
    for name, (u, d) in parts.items():
        yield name + "_neg", u - d
        yield name + "_shift", u + d.roll(moved, (2, 3))
        yield name + "_noise", u + m.match(z, d)
        yield name + "_aligned", u + m.match(high, d)
        yield name + "_square", u + m.match(f.unit(z.abs()) * amp, d)
        yield name + "_samesign", u + m.match(d.abs() * f.unit(z.abs()), d)


def deployed(pack, z, obs, sigma_top):
    s, views, parts = comparison(pack, z, obs, sigma_top)
    for name, out in aux(pack, z, obs, s, parts):
        assert name not in views, name
        views[name] = out.clamp(0, 1)
    return s, views, parts


def record(b, x, nets, y, extra):
    row = assess(b, x, nets["resnet18"], y)
    row["other"] = {}
    if extra:
        for name in cr.FILES:
            preds = torch.cat([nets[name](part).argmax(1) for part in b.split(c.BATCH)])
            row["other"][name] = preds.tolist()
    return row


def diag(s, a, x, clean, views, parts):
    delta = a - x
    axes = (1, 2, 3)
    den = delta.square().sum(axes)

    def coef(q):
        return (q * delta).sum(axes) / den.clamp_min(1.0e-14)

    def aslist(v):
        return [float(s) if d > 0 else None for s, d in zip(v.tolist(), den.tolist())]

    def norm(q):
        return 255 * m.rms(q).flatten()

    def angle(q, k):
        return torch.nn.functional.cosine_similarity(q.flatten(1), k.flatten(1), dim=1, eps=1.0e-10)

    r20 = views["variance"] - clean["variance"]
    r1 = views["first"] - clean["first"]
    gap = coef(r20 - r1)
    truth = delta * gap[:, None, None, None]
    d = dict(delta=norm(delta).tolist(), alpha=s["alpha"].mean(axes).tolist(), gain_target=aslist(gap))
    for label, q in [
        ("return", views["variance"] - views["first"]),
        ("mean", a - s["mean"]),
        ("score", a - views["anchor"]),
        ("temporal", s["mean"] - s["mid"]),
        ("local", s["alpha"] * (a - s["mean"])),
    ] + [(name, views["variance"] - views[name]) for name in REFINED]:
        d[label + "_cos"] = aslist(angle(q, truth))
        d[label + "_delta"] = aslist(coef(q))
        d[label + "_error"] = aslist(norm(truth - q))
    for name, (base, texture) in parts.items():
        out = base + texture
        d[name + "_clipped"] = (((out > 1) | (out < 0)).float().mean(axes) * 100).tolist()
        d[name + "_texture"] = norm(texture).tolist()
        d[name + "_texture_cos"] = angle(texture, x - base).tolist()
        d[name + "_texture_better"] = (
            norm(views[name + "_new"] - x) < norm(base.clamp(0, 1) - x)
        ).tolist()
    return d


@torch.no_grad()
def score(case):
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device)
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
    if case in ("dev", "oldfield"):
        previous, old = read(c.PARENT / ("main.json.gz" if case == "dev" else "repeat.json.gz"))
        assert all(
            previous[k] == info[k] for k in ("images", "labels", "ids", "field", "schedule", "network")
        )
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        s, views, parts = deployed(pack, z, obs, info["sigma_top"])
        if not i:
            assert route == "clean"
            x = pack["raw"]
            clean = views
        rows = {}
        for name, b in views.items():
            row = record(b, x, nets, y, name in OTHER)
            if i:
                row.update(response(b, clean[name], pack["raw"] - x))
            rows[name] = row
        if case in ("dev", "oldfield"):
            for name in ("variance", "adaptive", "middle", "single", "mean"):
                assert rows[name]["pred"] == old[route]["views"][name]["pred"]
        results[route] = dict(views=rows, diagnostic=diag(s, pack["raw"], x, clean, views, parts))
        print(
            case,
            route,
            {
                k: sum(a == b for a, b in zip(info["labels"], r["pred"]))
                for k, r in rows.items()
                if k in PROPOSED + REFINED + ("single", "anchor", "core")
            },
            flush=True,
        )
    c.atomic_json(DOC / f"{case}.json", info)
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (DOC / f"{case}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(301010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or SPECS:
            score(case)
