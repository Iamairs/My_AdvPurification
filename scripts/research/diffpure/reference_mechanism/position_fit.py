"""Learn from repeated original or randomly translated clean first estimates. No test labels used."""
import time

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, reg, ro, save, sha, valid, write_rows
import embedding as study
import position_features as pf
from noise_matrix import data as matrix

CACHE = OUT/"position_fits"
KINDS = ("once", "fixed", "shift")
WIDTH = 896


def variants(spec):
    source = read(DOC/"noise_matrix.json")
    meta = read(DOC/"position_features.json")
    assert meta["parent"] == json_hash(source) and meta["script"] == sha(pf.__file__)
    assert meta["code"] == sha(pf.ablation.__file__) and meta["shifts"] == sha(pf.capture.__file__)
    assert source["source"] == json_hash(spec)
    return meta, source


def training(spec, source, meta, kind):
    train = fetch(spec, "train", "clean")
    initial = matrix(spec, source, 180, 180, "train")
    assert initial["ids"] == train["ids"]
    assert json_hash(train["ids"]) == meta["split"]
    inputs = [initial["stats"]["clean"]]
    if kind != "once":
        inputs += [load(*pf.key(meta, "train", 180, 180, f"{kind}_{k}")) for k in (1, 2, 3)]
    data = torch.stack(inputs)
    return data, train["deep"][:, 0]


def fit_mlp(data, target, seed):
    torch.manual_seed(seed)
    mean, scale = target.mean(0), (target-target.mean(0)).square().mean().sqrt()
    y = (target-mean)/scale
    x = reg.flat(data.flatten(0, 1))
    center = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-5)
    x = ((x-center)/std).view(len(data), len(target), WIDTH)
    model = study.emb.Regression(WIDTH)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 60, eta_min=5e-5)
    rng = torch.Generator().manual_seed(seed+100)
    trace = []
    for epoch in range(60):
        total = 0.
        for ix in torch.randperm(len(target), generator=rng).split(128):
            v = x[(ix+epoch) % len(x), ix]
            loss = torch.nn.functional.mse_loss(model(v), y[ix])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach())*len(ix)
        schedule.step()
        if (epoch+1) % 10 == 0:
            trace.append(dict(epoch=epoch+1, loss=total/len(target)))
    return dict(state=model.state_dict(), center=center, std=std, output_mean=mean, scale=scale, trace=trace)


def config(meta):
    return dict(input=json_hash(meta), script=sha(__file__), code=sha(study.emb.__file__),
                reference=sha(ro.__file__), seeds=list(study.SEEDS), steps=60, batch=128, modes=list(KINDS),
                device="cpu", torch=str(torch.__version__), ridge=.1, targets="unshifted_clean_gap")


def key(info, kind, seed):
    return CACHE/f"{kind}_{seed}.pt", [json_hash(info), kind, seed]


def main():
    spec = begin()
    meta, source = variants(spec)
    info = config(meta)
    paths.write_once(DOC/"position_fits.json", info)
    start, trace = time.monotonic(), []
    for kind in KINDS:
        x, y = training(spec, source, meta, kind)
        for seed in study.SEEDS:
            path, identity = key(info, kind, seed)
            if not valid(path, identity):
                save(path, fit_mlp(x, y, seed), identity)
            result = load(path, identity)
            trace.extend(dict(kind=kind, seed=seed, **r) for r in result["trace"])
            print(kind, seed, round(time.monotonic()-start, 1), flush=True)
        path, identity = key(info, kind, "krr")
        if not valid(path, identity):
            fit = ro.SemanticReference(reg.select(x.flatten(0, 1)), y.repeat(len(x), 1))
            save(path, fit.state_dict(), identity)
        print(kind, "krr", round(time.monotonic()-start, 1), flush=True)
    write_rows(DOC/"position_fit_trace.csv", trace)


if __name__ == "__main__":
    main()
