"""Keep the ordinary fourth-stage prediction MLP fixed across all pre-screened image operators."""
import argparse
from collections import defaultdict
from statistics import mean, stdev
import time

import numpy as np
import torch

from common import (DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, reg,
                    save, sha, valid, write_rows)
from paired_readouts import draws
import embedding as study
import noise_matrix as nm
import sweep
import capacity_train as ct

SPLITS = ("train", "test")
ROUTES = ("clean", "pgd", "aa")
BASELINE = "native_100_180"
GROUPS = {
    "operators": ("noise_matrix", "selection", "cheap", "cheap_selection", "plain",
                  "noise_training", "ordinary_condition"),
    "capacity": ("capacity", *(f"capacity_{seed}_eval" for seed in ct.SEEDS)),
}


def operators(spec, stage, sources, ids):
    def checked(packs):
        for split, pack in zip(SPLITS, packs):
            if pack["ids"] != ids[split]:
                raise ValueError(f"Different {split} image order")
        return packs[0]["stats"]["clean"], packs[1]["stats"]

    if stage == "capacity":
        for mode in ct.MODES:
            for q in (180, 100):
                for seed in ct.SEEDS:
                    meta = sources[f"capacity_{seed}_eval"]
                    values = [load(ct.ROOT/"evaluation"/f"{mode}_{seed}_{q}_{s}.pt",
                                   [json_hash(meta), mode, q, s]) for s in SPLITS]
                    yield f"large_{mode}_{q}_180", seed, checked(values)
        return
    yield BASELINE, 0, checked([nm.data(spec, sources["noise_matrix"], 100, 180, s) for s in SPLITS])
    for name in sources["selection"]["confirm"]:
        yield name, 0, checked([sweep.results(spec, name, s) for s in SPLITS])
    for name in sources["cheap_selection"]["confirm"]:
        yield name, 0, checked([load(OUT/"cheap"/name/f"{s}.pt", [json_hash(sources["cheap"]), name, s])
                                for s in SPLITS])
    for mode in ("direct", "fixed", "varied"):
        seeds = (sources["plain"]["seed"],) if mode == "direct" else sources["noise_training"]["seeds"]
        for seed in seeds:
            if mode == "direct":
                values = [load(OUT/"plain/cnn_180"/f"{s}.pt", [json_hash(sources["plain"]), s]) for s in SPLITS]
            else:
                values = [load(OUT/"noise_training"/f"{mode}_{seed}"/f"{s}.pt",
                               [json_hash(sources["noise_training"]), mode, seed, s]) for s in SPLITS]
            yield f"small_{mode}_180_180", seed, checked(values)
            def shifted(s, rt):
                return load(OUT/"ordinary_condition"/f"{mode}_{seed}_{s}_{rt}.pt",
                            [json_hash(sources["ordinary_condition"]), mode, seed, s, rt])
            yield f"small_{mode}_100_180", seed, (shifted("train", "clean"), {r: shifted("test", r) for r in ROUTES})


def predict(raw, views, deep, fc, info, name, model):
    x = reg.flat(raw, "4")
    offset = deep.mean(0)
    scale = (deep-offset).square().mean().sqrt()
    assert x.shape == (2334, 1024) and set(views) == set(ROUTES)
    z = study.emb.standardize(x, x)
    result, trace = defaultdict(dict), []
    for seed in study.SEEDS:
        path = OUT/"matched_readers"/f"{name}_{model}_{seed}.pt"
        identity = [json_hash(info), name, model, seed]
        if not valid(path, identity):
            net, history = study.train(z, z, (deep-offset)/scale, seed, "mlp")
            save(path, dict(state=net.state_dict(), trace=history), identity)
        archive = load(path, identity)
        trace.extend(dict(method=name, model=model, **r) for r in archive["trace"])
        net = study.emb.Regression(x.shape[1]).eval()
        net.load_state_dict(archive["state"])
        with torch.no_grad():
            for route, v in views.items():
                target = net(study.emb.standardize(x, reg.flat(v, "4")))*scale+offset
                if not torch.isfinite(target).all():
                    raise ValueError(f"Nonfinite {name} readout")
                result[route][seed] = fc(target).argmax(1).numpy()
    return result, trace


def main(stage):
    spec = begin()
    train = fetch(spec, "train", "clean")
    fc = paths.classifier(spec, "cpu").backbone.fc
    test = sweep.results(spec, "raw", "test")
    ids = dict(train=train["ids"], test=test["ids"])
    labels = test["y"].numpy()
    assert len(set(ids["test"])) == len(labels) == 2425
    sources = {k: read(DOC/(k+".json")) for k in GROUPS[stage]}
    info = dict(source=json_hash(spec), train=json_hash(ids["train"]), test=json_hash(ids["test"]),
                inputs={k: json_hash(v) for k, v in sources.items()}, script=sha(__file__), architecture=sha(study.emb.__file__),
                fit=sha(study.__file__), extraction=sha(reg.__file__), layers="4", seeds=list(study.SEEDS),
                epochs=study.EPOCHS, torch=str(torch.__version__), cpu_threads=torch.get_num_threads())
    prefix = f"matched_readers_{stage}"
    paths.write_once(DOC/(prefix+".json"), info)
    ref = {(r["sample"], r["route"]): r for r in read_csv(DOC/"condition_items.csv")
           if r["actual"] == "100" and r["condition"] == "180"}
    baseline = {rt: np.array([[int(ref[sid, rt][f"mlp_4_{s}"]) for sid in ids["test"]]
                              for s in study.SEEDS]) for rt in ROUTES}
    records, scores, trace, groups = [], [], [], defaultdict(list)
    start = time.monotonic()
    for name, model, (raw, views) in operators(spec, stage, sources, ids):
        predictions, history = predict(raw, views, train["deep"][:, 0], fc, info, name, model)
        trace.extend(history)
        for rt in ROUTES:
            desc = dict(method=name, model=model, route=rt)
            pred = np.stack([predictions[rt][s] for s in study.SEEDS])
            if name == BASELINE and not np.array_equal(pred, baseline[rt]):
                raise ValueError("Re-fitted reference differs from independent MLP archive")
            hits = pred == labels
            groups[name, rt].append(hits)
            for s, h in zip(study.SEEDS, hits):
                scores.append(dict(**desc, seed=s, n=len(labels), correct=int(h.sum()), pct=round(100*h.mean(), 5)))
            for sid, y, cols in zip(ids["test"], labels, pred.T):
                records.append(dict(**desc, sample=sid, label=int(y), **{f"mlp_{s}": int(v)
                                                                       for s, v in zip(study.SEEDS, cols)}))
        print(name, model, [round(100*groups[name, rt][-1].mean(), 2) for rt in ROUTES],
              round(time.monotonic()-start, 1), flush=True)
    ix = draws(labels, n=3000)
    summary = []
    for (name, rt), group in groups.items():
        block = np.stack(group)
        expected = 3 if name.startswith(("large_", "small_fixed_", "small_varied_")) else 1
        if block.shape != (expected, 3, 2425):
            raise ValueError(f"Wrong fit count {name}")
        # Report reader and denoiser variability separately. Resample images only.
        acc = 100*block.mean(axis=2)
        contrast = 100*(block.mean((0, 1))-(baseline[rt] == labels).mean(0))
        lo, hi = np.quantile(contrast[ix].mean(1), [.025, .975])
        summary.append(dict(method=name, route=rt, n=len(labels), models=expected, readers=3,
                            mean=round(float(acc.mean()), 5), model_sd=round(stdev(acc.mean(1).tolist()), 5)
                            if expected > 1 else None, reader_sd=round(mean(stdev(d.tolist()) for d in acc), 5),
                            baseline=BASELINE, delta=round(float(contrast.mean()), 5),
                            lo=round(float(lo), 5), hi=round(float(hi), 5)))
    for suffix, table in (("items", records), ("scores", scores), ("trace", trace), ("summary", summary)):
        write_rows(DOC/f"{prefix}_{suffix}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(GROUPS))
    main(parser.parse_args().stage)
