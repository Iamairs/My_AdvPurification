"""Ordinary one-step readouts for the two fixed off-diagonal q/t pairs."""
from statistics import mean, stdev
import time

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, save, sha, tr, valid, write_rows
import embedding as study
import noise_matrix as nm
from paired_readouts import draws, paired
from position_features import CONDITIONS

ROOT = OUT/"condition_readout"


def fit_key(meta, q, t, layers, seed):
    return ROOT/f"{q}_{t}_{layers}_{seed}.pt", [json_hash(meta), q, t, layers, seed]


def main():
    spec = begin()
    source = read(DOC/"noise_matrix.json")
    assert source["source"] == json_hash(spec) and source["script"] == sha(nm.__file__)
    fc = paths.classifier(spec, "cpu").backbone.fc
    train = fetch(spec, "train", "clean")
    y = train["deep"][:, 0]
    offset = y.mean(0)
    scale = (y-offset).square().mean().sqrt()
    levels = CONDITIONS[1:]
    meta = dict(parent=json_hash(source), net=sha(study.emb.__file__), training=sha(study.__file__),
                script=sha(__file__), configs=[list(p) for p in levels], seeds=list(study.SEEDS),
                layers=["123", "4", "1234"], device="cpu")
    paths.write_once(DOC/"condition_readout.json", meta)
    start = time.monotonic()
    prior = {(r["sample"], r["route"]): r for r in read_csv(DOC/"sweep_test_pred.csv")}
    scores, items, deltas, history = [], [], [], []
    for q, t in levels:
        original, test = [nm.data(spec, source, q, t, split) for split in ("train", "test")]
        assert original["ids"] == train["ids"]
        raw = original["stats"]["clean"]
        label = test["y"]
        ix = draws(label, n=3000)
        predictions = {route: {} for route in test["stats"]}
        for layers in ("1", "2", "3", "4", "123", "1234"):
            fit = ro.SemanticReference(reg.select(raw, layers), y)
            for rt, value in test["stats"].items():
                predictions[rt][f"krr_{layers}"] = fc(fit(reg.select(value, layers))).argmax(1)
            if layers not in meta["layers"]:
                continue
            x = reg.flat(raw, layers)
            clean = reg.flat(train["stats"][:, 0], layers)
            for seed in study.SEEDS:
                path, identity = fit_key(meta, q, t, layers, seed)
                if not valid(path, identity):
                    model, trace = study.train(study.emb.standardize(x, x), study.emb.standardize(clean, clean),
                                               (y-offset)/scale, seed, "mlp")
                    save(path, dict(state=model.state_dict(), trace=trace), identity)
                run = load(path, identity)
                history.extend(dict(actual=q, condition=t, layers=layers, **r) for r in run["trace"])
                model = study.emb.Regression(x.size(1)).eval()
                model.load_state_dict(run["state"])
                with torch.no_grad():
                    for rt, value in test["stats"].items():
                        vector = model(study.emb.standardize(x, reg.flat(value, layers)))*scale+offset
                        predictions[rt][f"mlp_{layers}_{seed}"] = fc(vector).argmax(1)
            print(q, t, layers, round(time.monotonic()-start, 1), flush=True)
        supervised = ro.SemanticReference(reg.select(raw), torch.nn.functional.one_hot(train["y"], 10).float())
        gap = tr.blocks(raw)[3][:, :512]
        for rt, value in test["stats"].items():
            pred = predictions[rt]
            v = tr.blocks(value)[3][:, :512]
            pred["fc"] = fc(v).argmax(1)
            pred["affine"] = fc((v-gap.mean(0))*(y.std(0)/gap.std(0).clamp_min(1e-5))+offset).argmax(1)
            pred["supervised"] = supervised(reg.select(value)).argmax(1)
            for ref in ("dm_180", "dm_220"):
                pred[ref] = torch.tensor([int(prior[sid, rt][ref]) for sid in test["ids"]])
            for name in pred:
                correct = pred[name] == label
                scores.append(dict(actual=q, condition=t, route=rt, method=name, n=len(label),
                                   correct=int(correct.sum()), pct=round(100*float(correct.double().mean()), 4)))
            for other in ("dm_180", "dm_220", "krr_4", "krr_1234", "supervised"):
                deltas.append(dict(actual=q, condition=t, route=rt, method="krr_123", reference=other,
                                   **paired((pred["krr_123"] == label).numpy(), (pred[other] == label).numpy(), ix)))
            columns = {k: v.tolist() for k, v in pred.items()}
            for i, sid in enumerate(test["ids"]):
                items.append(dict(actual=q, condition=t, route=rt, sample=sid, label=int(label[i]),
                                  **{k: v[i] for k, v in columns.items()}))
    summary = []
    for q, t in levels:
        for rt in ("clean", "pgd", "aa"):
            for layers in meta["layers"]:
                values = [r["pct"] for r in scores if r["actual"] == q and r["condition"] == t and r["route"] == rt
                          and r["method"].startswith("mlp_"+layers+"_")]
                assert len(values) == 3
                summary.append(dict(actual=q, condition=t, route=rt, layers=layers, seeds=3,
                                    mean=round(mean(values), 4), sd=round(stdev(values), 4)))
    write_rows(DOC/"condition_readout.csv", scores)
    write_rows(DOC/"condition_paired.csv", deltas)
    write_rows(DOC/"condition_mlp.csv", summary)
    write_rows(DOC/"condition_items.csv", items)
    write_rows(DOC/"condition_trace.csv", history)


if __name__ == "__main__":
    main()
