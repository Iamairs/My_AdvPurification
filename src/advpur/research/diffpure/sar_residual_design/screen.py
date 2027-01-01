"""First two validation gates, using the same 100 originals and fields throughout."""

import itertools
import time

import torch

from ....common.artifacts import atomic_json
from ..paired_displacement import drift, mechanism
from ..reference_mechanism.image_measures import measures
from . import model, protocol as p
from .objectives import controls, margin
from .statistics import intervals

DEST = p.DOC / "screen"
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def residuals(reader, x, y, views, ids, plan):
    def m(q):
        return margin(p.scores(reader, q), y)

    mc = m(x)
    mb, ms = m(views.light), m(views.strong)
    groups = {"all": torch.ones_like(mc, dtype=torch.bool), "B_wrong_S_right": (mb < 0) & (ms > 0),
              "B_right": mb > 0, "B_wrong_S_wrong": (mb < 0) & (ms < 0)}
    summary, records = [], []
    for name, image in (("B", views.light), ("S", views.strong)):
        for symmetric in (False, True):
            rng = torch.Generator(device=x.device).manual_seed(plan["sign_seed"])
            controls_x, eligible = controls(x, image, rng, symmetric=symmetric)
            r = image - x
            if symmetric:
                r = r.sign() * torch.minimum(r.abs(), torch.minimum(x, 1 - x))
            observed = (x + r).clamp(0, 1) if symmetric else image
            for control in controls_x:
                torch.testing.assert_close((control - x).abs(), (observed - x).abs(), rtol=0, atol=1.2e-7)
                if control.min() < 0 or control.max() > 1:
                    raise ValueError("Illegal matched residual")
            base = m(observed)
            c1, c2 = [m(q) for q in controls_x]
            inverse = m((x - r).clamp(0, 1)) if symmetric else None
            remaining = (r.square().flatten(1).sum(1)
                         / (image - x).square().flatten(1).sum(1).clamp_min(1e-20))
            delta = (c1 + c2) / 2 - base
            for j, sid in enumerate(ids):
                records.append(dict(id=sid, label=int(y[j]), candidate=name, symmetric=int(symmetric),
                                    clean=float(mc[j]), B=float(mb[j]), S=float(ms[j]), observed=float(base[j]),
                                    random1=float(c1[j]), random2=float(c2[j]), eligible=float(eligible[j]),
                                    retained=float(remaining[j]), reverse=float(inverse[j]) if symmetric else ""))
            for group, mask in groups.items():
                if not mask.any():
                    continue
                def avg(v):
                    return float(v[mask].double().mean())

                lo, hi = intervals(delta[mask, None].cpu(), y[mask].cpu(), plan["bootstrap_seed"])[:, 0]
                row = dict(candidate=name, symmetric=int(symmetric), subset=group, n=int(mask.sum()),
                           observed_correct=int(((base > 0) & mask).sum()), margin=avg(base),
                           controls_correct=(avg(c1 > 0) + avg(c2 > 0)) / 2, gap=avg(delta),
                           gap1=avg(c1 - base), gap2=avg(c2 - base), low=lo, high=hi,
                           eligible=avg(eligible), retained=avg(remaining),
                           reverse_correct=avg(inverse > 0) if symmetric else "")
                summary.append(row)
                if not symmetric:
                    print(name, group, row["n"], "margin gap", round(avg(delta), 3),
                          [round(v, 3) for v in (lo, hi)], "eligible", round(avg(eligible), 4), flush=True)
    p.save_csv(DEST / "residuals.csv", records)
    p.save_csv(DEST / "direction.csv", summary)


def grid(reader, x, y, pair):
    rows = []
    for mode in ("dual", "pixel", "tied", "texture"):
        pairs = itertools.product(LEVELS, repeat=2) if mode in ("dual", "texture") else zip(LEVELS, LEVELS)
        for a, u in pairs:
            gates = x.new_tensor([a, u])[None, :, None, None].expand(len(x), -1, -1, -1)
            q = model.fuse(pair, gates, mode)
            if a == u and a in (0, 1):
                torch.testing.assert_close(q, pair[int(a)], rtol=0, atol=0)
            hit = p.scores(reader, q).argmax(1) == y
            stats = measures(q, x)
            rows.append(dict(mode=mode, amplitude=a, layout=u, n=len(y), correct=int(hit.sum()),
                             **{k: float(v.double().mean()) for k, v in stats.items()}))
    p.save_csv(DEST / "grid.csv", rows)
    for row in rows:
        if all(r["correct"] < row["correct"] or r["rmse"] >= row["rmse"] for r in rows):
            print(row["mode"], row["amplitude"], row["layout"], row["correct"], round(row["rmse"], 3))


def check_model(purifier, image, z, reader, y):
    calls = []
    hook = purifier.model.register_forward_hook(lambda net, args, out: calls.append(int(args[1][0])))
    try:
        pair = model.generate(purifier, image, z)
    finally:
        hook.remove()
    if calls != [1, 1, *mechanism.schedule(purifier)[0]]:
        raise ValueError("Unexpected diffusion evaluations")
    dp, dn = (drift.probe(purifier, image, sign * z) - image for sign in (1, -1))
    torch.testing.assert_close(pair.light, (image + 2 * ((dp + dn) * 0.5)).clamp(0, 1), rtol=0, atol=0)
    torch.testing.assert_close(pair.strong, mechanism.reconstruct(purifier, image, z, "end_one"), rtol=0, atol=0)
    # A random mixer is used solely for the smoke gradient, never for performance reporting.
    net = model.LocalMixer(torch.zeros(6), torch.ones(6)).to(image.device).eval().requires_grad_(False)
    with torch.enable_grad():
        a = image.detach().requires_grad_(True)
        q = model.ResidualPurifier(purifier, net)(a, z)
        grad, = torch.autograd.grad(margin(reader(q), y).sum(), a)
        norms = grad.flatten(1).norm(dim=1)
        if not (torch.isfinite(norms) & (norms > 0)).all():
            raise ValueError("Invalid full-chain input gradient")
    return dict(times=calls, endpoint_exact=True, smoke_only_grad_norms=norms.tolist())


@torch.no_grad()
def run(cfg, plan, root, device):
    data = p.development(cfg)
    reader, _ = p.resources.frozen_reader(cfg, data, device)
    pur = p.diffusion(cfg, device)
    val = data["val"]
    ids = p.spatial.sample(val.labels, plan["subset_seed"])
    part = p.spatial.subset(val, ids)
    x, a, y = [v.to(device) for v in (part.clean, part.observed, part.labels)]
    seed = plan["fields"]["val"]
    z = p.noise(val, seed)[ids].to(device)
    batch = plan["batch_generate"]
    check = check_model(pur, a[:2], z[:2], reader, y[:2])
    print("checked", check, flush=True)
    start = time.monotonic()
    groups = [model.generate(pur, u, v) for u, v in zip(a.split(batch), z.split(batch), strict=True)]
    pair = model.Candidates(*(torch.cat(v) for v in zip(*groups)))
    print("candidates", len(ids), round(time.monotonic() - start, 2), "s", flush=True)
    residuals(reader, x, y, pair, part.ids, plan)
    grid(reader, x, y, pair)
    atomic_json(DEST / "protocol.json", dict(identity=p.identity(part, seed, batch), check=check,
                selection=plan["subset_seed"], ids=part.ids, field=p.resources.tensor_digest([z]),
                sign_seed=plan["sign_seed"], bootstrap=plan["bootstrap_seed"],
                clean_correct=int((p.scores(reader, x).argmax(1) == y).sum()),
                attacked_correct=int((p.scores(reader, a).argmax(1) == y).sum())))
