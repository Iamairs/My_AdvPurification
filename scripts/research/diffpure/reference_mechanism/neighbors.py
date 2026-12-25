"""Audit first-step predictors and quantify dependence on the nearest training examples."""
import time

import torch

from common import (DOC, atomic_json, begin, cached, json_hash, metric, paths, reg, ro,
                    sha, train_id, write_rows, capture, read_csv)


@torch.no_grad()
def main():
    start = time.monotonic()
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    stats, target, y, ids, _ = cached(spec)
    train = stats["train"]["clean"]
    rows, detail = [], []
    archived = {(r["route"], r["sample"]): r
                for r in read_csv(capture.DOC/"fixed/test_images.csv")}
    for layers in ("123", "1", "2", "3", "4", "1234"):
        model = ro.SemanticReference(reg.select(train, layers), target)
        x = model.anchors
        inv = reg.deletion_terms(model) if layers == "123" else None
        for split in ("val", "test"):
            for route, v in stats[split].items():
                q = reg.select(v, layers)
                enc = model.encode(q)
                sim = enc @ x.T
                order = sim.argsort(descending=True, stable=True)
                scores = {"krr": model(q), "linear": reg.ridge(x, target, enc),
                          "knn1": target[order[:, 0]], "knn10": target[order[:, :10]].mean(1)}
                if layers == "123":
                    gen = torch.Generator().manual_seed(1967)
                    rand = torch.rand(sim.shape, generator=gen).argsort(1)
                    for n in (1, 10, 50):
                        for kind, idx in (("near", order), ("random", rand)):
                            scores[f"drop_{kind}_{n}"] = reg.delete(model, inv, enc, idx[:, :n])
                    # Randomly permute the pairing of the clean deep targets, keeping the prior.
                    shuffled = target[torch.randperm(len(x), generator=gen)]
                    scores["mismatched"] = model.center + model.kernel(enc, x) @ (
                        inv @ (shuffled-model.center).double()).float()
                decisions = {k: fc(p).argmax(1) for k, p in scores.items()}
                base = decisions["krr"] == y[split]
                for name, vec in scores.items():
                    right = decisions[name] == y[split]
                    rows.append(dict(split=split, route=route, layers=layers, method=name,
                                     **metric(fc, vec, y[split]), gain=int((~base & right).sum()),
                                     loss=int((base & ~right).sum()),
                                     pred_changes=int((decisions[name] != decisions["krr"]).sum())))
                if layers == "123":
                    for i, sid in enumerate(ids[split]):
                        cls = {k: int(d[i]) for k, d in decisions.items()}
                        if split == "test" and int(archived[route, sid]["pred_joint"]) != cls["krr"]:
                            raise ValueError(f"Different cached joint prediction {sid}")
                        detail.append(dict(split=split, route=route, sample=sid, label=int(y[split][i]),
                                           nearest=ids["train"][int(order[i, 0])],
                                           similarity=round(float(sim[i].max()), 7), **cls))
        print(layers, round(time.monotonic()-start, 1), flush=True)
    write_rows(DOC/"neighbors.csv", rows)
    write_rows(DOC/"neighbor_items.csv", detail)
    atomic_json(DOC/"neighbors.json", dict(source=train_id(spec), script=sha(__file__),
                reg=sha(reg.__file__), splits={s: json_hash(v) for s, v in ids.items()},
                ridge=.1, random=1967, seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
