"""Ordinary feature regression at fixed noise levels and across independent observations."""
from statistics import mean, stdev
import time

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, reg, save, sha, valid, write_rows
import embedding as study
import replicates as rp
from sweep import results


def main():
    spec = begin()
    data = fetch(spec, "train", "clean")
    fc = paths.classifier(spec, "cpu").backbone.fc
    prior = read(DOC/"embedding.json")
    draws = read(DOC/"replicates.json")
    assert prior["code"] == sha(study.emb.__file__) and prior["script"] == sha(study.__file__)
    assert draws["source"] == json_hash(spec) and draws["script"] == sha(rp.__file__)
    old = {(r["sample"], r["route"]): r for r in read_csv(DOC/"embedding_items.csv") if r["split"] == "test"}
    meta = dict(parent=json_hash(prior), inputs=json_hash(draws), script=sha(__file__), seeds=list(study.SEEDS),
                layers=["123", "4", "1234"], levels=draws["stages"], calls=[1, 4], mode="mlp", device="cpu")
    paths.write_once(DOC/"ordinary.json", meta)
    start = time.monotonic()
    target = data["deep"][:, 0]
    offset = target.mean(0)
    scale = (target-offset).square().mean().sqrt()
    rows, items, history = [], [], []
    for level in meta["levels"]:
        source, test = [results(spec, f"dm_{level}", split) for split in ("train", "test")]
        assert source["ids"] == data["ids"] and json_hash(test["ids"]) == draws["ids"]
        stats = {rt: [v]+[load(*rp.key(draws, level, seed, rt)) for seed in draws["seeds"][1:]]
                 for rt, v in test["stats"].items()}
        for layers in meta["layers"]:
            raw = reg.flat(data["stats"][:, 1] if level == 180 else source["stats"]["clean"], layers)
            x = study.emb.standardize(raw, raw)
            clean = reg.flat(data["stats"][:, 0], layers)
            clean = study.emb.standardize(clean, clean)
            for seed in study.SEEDS:
                if level == 180 and layers == "123":
                    run = load(OUT/"embedding"/f"mlp_{seed}.pt", [json_hash(prior), "mlp", seed])
                else:
                    path = OUT/"ordinary"/f"{level}_{layers}_{seed}.pt"
                    identity = [json_hash(meta), level, layers, seed]
                    if not valid(path, identity):
                        net, trace = study.train(x, clean, (target-offset)/scale, seed, "mlp")
                        save(path, dict(state=net.state_dict(), trace=trace), identity)
                    run = load(path, identity)
                history.extend(dict(level=level, layers=layers, **r) for r in run["trace"])
                model = study.emb.Regression(raw.shape[1]).eval()
                model.load_state_dict(run["state"])
                with torch.no_grad():
                    for route, views in stats.items():
                        scores = []
                        for v in views:
                            q = study.emb.standardize(raw, reg.flat(v, layers))
                            scores.append(fc(model(q)*scale+offset))
                        scores = torch.stack(scores)
                        assert torch.isfinite(scores).all()
                        y = test["y"]
                        preds = {f"n{n}": scores[:n].mean(0).argmax(1) for n in meta["calls"]}
                        if level == 180 and layers == "123":
                            expected = [int(old[s, route][f"mlp_{seed}"]) for s in test["ids"]]
                            if sum(a != b for a, b in zip(preds["n1"].tolist(), expected)) > 1:
                                raise ValueError("Check replay of first-step features")
                        desc = dict(level=level, layers=layers, seed=seed, route=route)
                        for method, classes in preds.items():
                            rows.append(dict(**desc, calls=int(method[1:]), width=raw.shape[1], n=len(y),
                                             pct=round(100*float((classes == y).double().mean()), 4),
                                             correct=int((classes == y).sum())))
                        for i, sid in enumerate(test["ids"]):
                            items.append(dict(**desc, sample=sid, label=int(y[i]), **{k: int(v[i]) for k, v in preds.items()}))
                print(level, layers, seed, [r["pct"] for r in rows[-6:]], round(time.monotonic()-start, 1), flush=True)
    summary = []
    fields = ("level", "layers", "route", "calls")
    group = lambda r: tuple(r[k] for k in fields)
    for key in dict.fromkeys(group(r) for r in rows):
        values = [r["pct"] for r in rows if group(r) == key]
        assert len(values) == 3
        summary.append(dict(**dict(zip(fields, key)), n=2425, seeds=3,
                            mean=round(mean(values), 4), sd=round(stdev(values), 4)))
    write_rows(DOC/"ordinary.csv", summary)
    write_rows(DOC/"ordinary_scores.csv", rows)
    write_rows(DOC/"ordinary_trace.csv", history)
    write_rows(DOC/"ordinary_items.csv", items)


if __name__ == "__main__":
    main()
