"""Paired position sensitivity for original, repeated clean, translated and q/t controls."""
from collections import defaultdict
from statistics import mean, stdev

import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, sha, write_rows
import position_fit as pf
import position_features as obs
from paired_readouts import draws, paired
from noise_matrix import data as matrix


def load_fit(info, mode):
    state = load(*pf.key(info, mode, "krr"))
    n = state["anchors"].shape[0]
    # The checkpoint already contains all fitted statistics and coefficients.
    krr = ro.SemanticReference.__new__(ro.SemanticReference)
    torch.nn.Module.__init__(krr)
    krr.count = 3
    for name, value in state.items():
        krr.register_buffer(name, value)
    assert n in (2334, 9336) and krr.anchors.shape[1] == pf.WIDTH
    models = []
    for seed in info["seeds"]:
        ck = load(*pf.key(info, mode, seed))
        model = pf.study.emb.Regression(pf.WIDTH).eval()
        model.load_state_dict(ck["state"])
        models.append((seed, model, ck))
    return krr, models


def classify(features, methods, fc):
    outputs = {}
    for method, (kernel, networks) in methods.items():
        outputs[method] = fc(kernel(reg.select(features))).argmax(1)
        for seed, mlp, ck in networks:
            x = (reg.flat(features)-ck["center"])/ck["std"]
            y = mlp(x)*ck["scale"]+ck["output_mean"]
            outputs[f"{method}_mlp_{seed}"] = fc(y).argmax(1)
    return outputs


def augmented(spec, meta, source, train, fc):
    info = read(DOC/"position_fits.json")
    assert info == pf.config(meta)
    fits = {kind: load_fit(info, kind) for kind in pf.KINDS}
    for actual, condition in obs.CONDITIONS[1:]:
        data = matrix(spec, source, actual, condition, "train")
        assert data["ids"] == train["ids"]
        fits[f"q{actual}_t{condition}"] = (ro.SemanticReference(reg.select(data["stats"]["clean"]),
                                                                 train["deep"][:, 0]), [])
    return fits


def summarize(group, y, predictions, rows, deltas):
    ix = draws(y, n=3000)
    for name, v in predictions.items():
        correct = v == y
        rows.append(dict(**group, method=name, n=len(y), correct=int(correct.sum()),
                         pct=round(100*float(correct.double().mean()), 4)))
        if name in ("shift", "fixed", "q100_t180", "q180_t260"):
            for baseline in (("fixed", "once") if name == "shift" else ("once",)):
                diff = paired(correct.numpy(), (predictions[baseline] == y).numpy(), ix)
                deltas.append(dict(**group, method=name, baseline=baseline, **diff))


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    meta, source = pf.variants(spec)
    train = fetch(spec, "train", "clean")
    transfer = read(paths.BASE/"transfer/protocol.json")
    assert meta["transfer"] == json_hash(transfer)
    ids = transfer["ids"]
    lookup = {(r["sample"], r["route"], int(r["dy"]), int(r["dx"])): r
              for r in read_csv(DOC/"position_items.csv") if r["field"] == "fixed"}
    y = torch.tensor([int(lookup[s, "clean", 0, 0]["label"]) for s in ids])
    methods = augmented(spec, meta, source, train, fc)
    original = {k: methods[k] for k in pf.KINDS}
    scores, deltas, detail = [], [], []

    def record(group, stats, keys, labels):
        pred = classify(stats[180, 180], original, fc)
        for q, t in obs.CONDITIONS[1:]:
            name = f"q{q}_t{t}"
            pred.update(classify(stats[q, t], {name: methods[name]}, fc))
        summarize(group, labels, pred, scores, deltas)
        cols = {k: v.tolist() for k, v in pred.items()}
        for i, sid in enumerate(keys):
            detail.append(dict(**group, sample=sid, label=int(labels[i]), **{k: v[i] for k, v in cols.items()}))
        return pred

    for route in obs.ROUTES:
        for dy, dx in obs.TEST:
            group = dict(domain="transfer", route=route, dy=dy, dx=dx)
            stats = {(q, t): load(*obs.key(meta, "transfer", q, t, f"{route}_{dy}_{dx}")) for q, t in obs.CONDITIONS}
            pred = record(group, stats, ids, y)
            if (dy, dx) in obs.OFFSETS:
                prior = torch.tensor([int(lookup[s, route, dy, dx]["joint"]) for s in ids])
                if int((prior != pred["once"]).sum()) > 1:
                    raise ValueError(f"Different baseline {group}")
        print(route, flush=True)
    full = {p: matrix(spec, source, *p, "test") for p in obs.CONDITIONS}
    for rt in ("clean", "pgd", "aa"):
        ref = full[180, 180]
        group = dict(domain="soc", route=rt, dy=0, dx=0)
        assert all(data["ids"] == ref["ids"] for data in full.values())
        record(group, {p: d["stats"][rt] for p, d in full.items()}, ref["ids"], ref["y"])
    aggregate = defaultdict(list)
    for r in scores:
        name = r["method"]
        if "_mlp_" in name:
            tag = (r["domain"], r["route"], r["dy"], r["dx"], name.split("_mlp_")[0])
            aggregate[tag].append(r["pct"])
    summary = []
    for (domain, route, dy, dx, mode), values in aggregate.items():
        assert len(values) == 3
        summary.append(dict(domain=domain, route=route, dy=dy, dx=dx, method=mode,
                            mean=round(mean(values), 4), sd=round(stdev(values), 4)))
    write_rows(DOC/"position_generalization.csv", scores)
    write_rows(DOC/"position_generalization_items.csv", detail)
    write_rows(DOC/"position_generalization_paired.csv", deltas)
    write_rows(DOC/"position_generalization_mlp.csv", summary)


if __name__ == "__main__":
    main()
