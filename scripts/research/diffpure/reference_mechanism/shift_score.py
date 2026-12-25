"""Evaluate the interaction between layer selection and position augmentation at fixed training cost."""
from collections import defaultdict
from statistics import mean, stdev
import time

import numpy as np
import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, read_csv, reg, save, sha, valid, write_rows
import condition_external as external
import shift_condition as sc
import embedding as study
from cross_vehicle import get_vv
from paired_readouts import draws
from noise_matrix import data as matrix

LAYERS = ("123", "4", "1234")
MODES = ("once", "fixed", "shift")


def fit(views, target, layers, seed):
    torch.manual_seed(seed)
    x = torch.stack([reg.flat(v, layers) for v in views])
    mu = x.flatten(0, 1).mean(0)
    sigma = x.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-5)
    x = (x-mu)/sigma
    offset = target.mean(0)
    scale = (target-offset).square().mean().sqrt()
    y = (target-offset)/scale
    model = study.emb.Regression(x.shape[-1])
    rng = torch.Generator().manual_seed(seed+100)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 60, eta_min=5e-5)
    trace = []
    for epoch in range(60):
        total = 0.
        for ix in torch.randperm(len(y), generator=rng).split(128):
            v = x[(ix+epoch) % len(x), ix]
            loss = torch.nn.functional.mse_loss(model(v), y[ix])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach())*len(ix)
        schedule.step()
        if (epoch+1) % 10 == 0:
            trace.append(dict(epoch=epoch+1, loss=total/len(y)))
    return dict(state=model.state_dict(), mu=mu, sigma=sigma, trace=trace)


def estimators(spec, source, meta, info):
    train = fetch(spec, "train", "clean")
    initial = matrix(spec, source, *sc.LEVEL, "train")
    assert train["ids"] == initial["ids"]
    target = train["deep"][:, 0]
    offset = target.mean(0)
    scale = (target-offset).square().mean().sqrt()
    original = read(DOC/"condition_readout.json")
    assert original["parent"] == json_hash(source)
    models, trace = {}, []
    start = time.monotonic()
    for mode in MODES:
        views = [initial["stats"]["clean"]]
        if mode != "once":
            views.extend(load(*sc.key(meta, "train", f"{mode}_{i}")) for i in (1, 2, 3))
        for layers in LAYERS:
            if mode == "once":
                x, networks = external.mlps(original, *sc.LEVEL, layers, views[0])
                for seed, model in networks:
                    models[mode, layers, seed] = (x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5), model)
                continue
            for seed in study.SEEDS:
                path = sc.ROOT/"fits"/f"{mode}_{layers}_{seed}.pt"
                key = [json_hash(info), mode, layers, seed]
                if not valid(path, key):
                    save(path, fit(views, target, layers, seed), key)
                item = load(path, key)
                model = study.emb.Regression(len(item["mu"])).eval()
                model.load_state_dict(item["state"])
                models[mode, layers, seed] = (item["mu"], item["sigma"], model)
                trace.extend(dict(mode=mode, layers=layers, seed=seed, **r) for r in item["trace"])
            print(mode, layers, round(time.monotonic()-start, 1), flush=True)
    write_rows(DOC/"shift_trace.csv", trace)
    return models, offset, scale


def views(spec, prior, source, meta):
    obs = sc.obs
    transfer = read(paths.BASE/"transfer/protocol.json")
    assert prior["transfer"] == json_hash(transfer)
    ids = transfer["ids"]
    labels = {r["sample"]: int(r["label"]) for r in read_csv(DOC/"position_items.csv")}
    y = torch.tensor([labels[sid] for sid in ids])
    for route in obs.ROUTES:
        for dy, dx in sc.TEST:
            key = f"{route}_{dy}_{dx}"
            domain = "new" if (dy, dx) in sc.EXTRA else "origin" if (dy, dx) == (0, 0) else "seen"
            if domain == "new":
                features = load(*sc.key(meta, "transfer", key))
            else:
                features = load(*obs.key(prior, "transfer", *sc.LEVEL, key))
            yield dict(domain=domain, route=route, dy=dy, dx=dx), ids, y, features
    data = matrix(spec, source, *sc.LEVEL, "test")
    for route, v in data["stats"].items():
        yield dict(domain="soc", route=route, dy=0, dx=0), data["ids"], data["y"], v
    vv, rows = get_vv(spec)
    for route in ("clean", "pgd"):
        full = load(*obs.key(prior, "vehicle", *sc.LEVEL, route))
        for name in ("BMP2", "T72"):
            index = [i for i, r in enumerate(rows) if r["name"] == name]
            ids = [vv["ids"][i] for i in index]
            yield dict(domain=name, route=route, dy=0, dx=0), ids, vv["y"][index], full[index]


@torch.no_grad()
def score(spec, prior, source, meta, models, offset, scale):
    fc = paths.classifier(spec, "cpu").backbone.fc
    original = {(r["sample"], r["route"]): r for r in read_csv(DOC/"condition_items.csv") if r["actual"] == "100"}
    rows, items, avg, deltas = [], [], [], []
    groups, truth = defaultdict(list), {}
    for desc, ids, y, feat in views(spec, prior, source, meta):
        d, rt = desc["domain"], desc["route"]
        if (d, rt) in truth:
            assert truth[d, rt][0] == ids and torch.equal(y, truth[d, rt][1])
        truth[d, rt] = ids, y
        pred = {}
        for (mode, layers, seed), (mu, sigma, model) in models.items():
            value = model((reg.flat(feat, layers)-mu)/sigma)
            p = fc(value*scale+offset).argmax(1)
            if d == "soc" and mode == "once":
                assert p.tolist() == [int(original[s, rt][f"mlp_{layers}_{seed}"]) for s in ids]
            rows.append(dict(**desc, mode=mode, layers=layers, seed=seed, n=len(y), correct=int((p == y).sum()),
                             pct=round(100*float((p == y).double().mean()), 4)))
            groups[d, rt, mode, layers, seed].append((p == y).numpy())
            pred[f"{mode}_{layers}_{seed}"] = p.tolist()
        for i, sid in enumerate(ids):
            items.append(dict(**desc, sample=sid, label=int(y[i]), **{k: v[i] for k, v in pred.items()}))
    for (d, rt), (ids, y) in truth.items():
        ix = draws(y, n=3000)
        hits = {}
        for mode in MODES:
            for layers in LAYERS:
                block = np.array([groups[d, rt, mode, layers, seed] for seed in study.SEEDS])
                assert block.shape == (3, {"seen": 8, "new": 4}.get(d, 1), len(ids))
                per_seed = (100*block.mean((1, 2))).tolist()
                avg.append(dict(domain=d, route=rt, mode=mode, layers=layers, n=len(y), offsets=block.shape[1],
                                seeds=3, mean=round(mean(per_seed), 4), sd=round(stdev(per_seed), 4)))
                hits[mode, layers] = block.mean((0, 1))
        for mode, layers in hits:
            refs = [(mode, "4")] if layers != "4" else []
            if mode == "shift":
                refs.extend([("fixed", layers), ("once", layers)])
            for ref, other in refs:
                # Match on source image, average over seeds and offsets before resampling.
                diff = 100*(hits[mode, layers]-hits[ref, other])
                lo, hi = np.quantile(diff[ix].mean(1), [.025, .975])
                deltas.append(dict(domain=d, route=rt, mode=mode, layers=layers, reference=ref, other=other,
                                   n=len(ids), pp=round(float(diff.mean()), 4),
                                   lo=round(float(lo), 4), hi=round(float(hi), 4)))
    for name, result in (("scores", rows), ("items", items), ("summary", avg), ("paired", deltas)):
        write_rows(DOC/f"shift_{name}.csv", result)


def main():
    spec = begin()
    prior, source = sc.variants(spec)
    meta = read(DOC/"shift_condition.json")
    assert meta["parent"] == json_hash(prior) and meta["script"] == sha(sc.__file__)
    info = dict(parent=json_hash(meta), script=sha(__file__), code=sha(study.emb.__file__), seeds=list(study.SEEDS),
                layers=list(LAYERS), epochs=60, batch=128, modes=list(MODES), device="cpu", torch=str(torch.__version__))
    paths.write_once(DOC/"shift_score.json", info)
    score(spec, prior, source, meta, *estimators(spec, source, meta, info))


if __name__ == "__main__":
    main()
