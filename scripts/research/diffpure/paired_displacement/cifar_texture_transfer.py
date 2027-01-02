"""Evaluate deployable outputs and, separately, paired offline substitutions."""

import gzip, json
from cifar_texture_collect import (
    ds,
    m,
    torch,
    load,
    DOC,
    PARENT,
    CASES,
    STEPS,
    BATCH,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from cifar_texture_screen import reader, tr
from summarize import read


def methods(v):
    yield "raw", v["raw"]
    yield "single", v["p20"]
    yield "negative", v["n20"]
    yield "average", tr.center(v, 20)
    yield "adaptive", m.shrink(v["p20"], v["n20"])
    for t in STEPS:
        yield f"t{t}", tr.cross(v, t, 20)
    for t in (1, 10, 20):
        for u in (1, 10):
            yield f"tex{t}_stat{u}", tr.cross(v, t, u)
    mu1, var1 = tr.moments(v, 1)
    mu20, var20 = tr.moments(v, 20)
    for t in (1, 20):
        yield f"tex{t}_early_mean", m.project(tr.center(v, t), mu1, var20)
        yield f"tex{t}_early_var", m.project(tr.center(v, t), mu20, var1)
    for k in (3, 5):
        for kind in ("high", "low"):
            yield f"{kind}{k}", tr.hybrid(v, kind, k)
    early, late = tr.center(v, 1), tr.center(v, 20)
    delta = early - late
    smooth = tr.drift.avg(delta, 3)
    high = delta - smooth
    target = tr.moments(v, 20)
    yield "matched_low", m.project(late + m.match(smooth, high), *target)
    yield "moved_high", m.project(late + high.roll((16, 16), (2, 3)), *target)
    yield "reverse_high", m.project(late - high, *target)
    yield "candidate", tr.candidate(v)


def assess(b, x, net, y):
    if not (b.min() >= 0 and b.max() <= 1):
        raise ValueError("Invalid image domain")
    logits = torch.cat([net(v) for v in b.split(BATCH)])
    score = logits.gather(1, y[:, None]).flatten()
    competitor = logits.scatter(1, y[:, None], float("-inf")).amax(1)
    qual = ds.quality("cifar10", b, x)
    row = dict(
        pred=logits.argmax(1),
        margin=score - competitor,
        **qual,
        local_std=255 * m.moments(b)[1].sqrt().flatten(1).mean(1),
    )
    return {k: v.tolist() for k, v in row.items()}


def response(b, clean, pert):
    v = b - clean
    axes = (1, 2, 3)
    den = pert.square().sum(axes)
    proj = (v * pert).sum(axes) / den.clamp_min(1.0e-15)
    return dict(
        response=(255 * v.square().mean(axes).sqrt()).tolist(),
        projection=[float(s) if d > 0 else None for s, d in zip(proj.tolist(), den.tolist())],
    )


def swaps(obs, base, views, clean):
    # Every substitution here requires the paired original. No substitution is a candidate.
    early = views["t1"] - clean["t1"]
    late = views["t20"] - clean["t20"]
    move = tr.parallel(late - early, obs["raw"] - base["raw"])
    shifted = move.roll((16, 16), (2, 3))
    yield "late_reduce", views["t20"] - move
    yield "late_shift", views["t20"] - shifted
    yield "late_scale", clean["t20"] + m.match(late, late - move)
    yield "early_add", views["t1"] + move
    yield "early_shift", views["t1"] + shifted
    yield "early_scale", clean["t1"] + m.match(early, early + move)
    for i, j in [(1, 20), (20, 1)]:
        yield f"base{i}_response{j}", clean[f"t{i}"] + (views[f"t{j}"] - clean[f"t{j}"])
    for t in (1, 10, 20):
        yield f"clean_tex{t}", m.project(tr.center(base, t), *tr.moments(obs, 20))
        yield f"clean_stats{t}", m.project(tr.center(obs, t), *tr.moments(base, 20))


@torch.no_grad()
def score(case, device):
    info, get = load(case, device)
    net = reader(device, info)
    y = torch.tensor(info["labels"], device=device)
    if case == "dev":
        previous, old = read(PARENT / "main.json.gz")
        assert previous["images"] == info["images"]
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        views = dict(methods(pack))
        if i == 0:
            assert route == "clean"
            base, clean = pack, views
        x = clean["raw"]
        rows = {}
        for name, b in views.items():
            row = assess(b, x, net, y)
            if i:
                row.update(response(b, clean[name], pack["raw"] - x))
            rows[name] = row
        if case == "dev":
            for k, ref in (
                ("t10", "middle"),
                ("t20", "variance"),
                ("single", "single"),
                ("adaptive", "adaptive"),
            ):
                assert rows[k]["pred"] == old[route]["views"][ref]["pred"]
        controls = {}
        if i:
            for name, b in swaps(pack, base, views, clean):
                controls[name] = assess(b.clamp(0, 1), x, net, y)
                controls[name]["clipped"] = 100.0 * ((b < 0) | (b > 1)).float().flatten(1).mean(1)
                controls[name]["clipped"] = controls[name]["clipped"].tolist()
        results[route] = dict(views=rows, oracle=controls)
        print(
            case,
            route,
            {
                k: sum(a == b for a, b in zip(info["labels"], r["pred"]))
                for k, r in rows.items()
                if k in ("single", "t1", "t10", "t20", "candidate", "tex1_stat1")
            },
            flush=True,
        )
    atomic_json(DOC / f"{case}.json", info)
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (DOC / f"{case}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(201010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for case in CASES:
            score(case, ds.cp.only_device())
