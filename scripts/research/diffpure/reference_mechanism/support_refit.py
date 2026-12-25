"""Audit similarity dependence by refitting the complete readout without selected training groups."""
from collections import defaultdict
import time

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, save, sha, valid, write_rows
import embedding as study
import clean_demo
from noise_matrix import data as matrix
from paired_readouts import draws, paired

ROOT = OUT/"support_refit"
SEED = 51918
K = 5


def partitions(anchors, labels):
    """Equal class counts in each near/random pair, including remainders for small classes."""
    rng = torch.Generator().manual_seed(SEED)
    groups = torch.empty_like(labels)
    random = torch.empty_like(labels)
    for y in labels.unique():
        idx = torch.where(labels == y)[0]
        x = anchors[idx].double()
        x = x-x.mean(0)
        _, vectors = torch.linalg.eigh(x@x.T)
        v = vectors[:, -1]
        scores = v*v[v.abs().argmax()].sign()
        order = scores.argsort(stable=True)
        assignment = torch.randperm(K, generator=rng)
        for g, members in enumerate(order.tensor_split(K)):
            groups[idx[members]] = assignment[g]
        random[idx] = groups[idx[torch.randperm(len(idx), generator=rng)]]
    for g in range(K):
        assert torch.equal(labels[groups == g].bincount(), labels[random == g].bincount())
    return dict(block=groups, random=random)


def choose(near, groups):
    votes = torch.nn.functional.one_hot(groups["block"][near], K).sum(1)
    fold = votes.argmax(1)
    overlap = {name: (g[near] == fold[:, None]).sum(1) for name, g in groups.items()}
    return fold, overlap


def run(spec, meta, train, data, test, groups, fold):
    start = time.monotonic()
    fc = paths.classifier(spec, "cpu").backbone.fc
    x = data["stats"]["clean"]
    y = train["deep"][:, 0]
    estimates = defaultdict(lambda: torch.full_like(test["y"], -1))
    for g in range(K):
        query = fold == g
        for mode, assignment in groups.items():
            keep = assignment != g
            key = [json_hash(meta), mode, g]
            path = ROOT/f"{mode}_{g}.pt"
            if not valid(path, key):
                nets = {"krr_4": ro.SemanticReference(reg.select(x[keep], "4"), y[keep])}
                for seed in study.SEEDS:
                    config = dict(reference=dict(layers="4", seed=seed))
                    nets[f"mlp_4_{seed}"] = clean_demo.fit(config, reg.flat(x[keep], "4"), y[keep])
                predictions = {}
                with torch.no_grad():
                    for rt, stats in test["stats"].items():
                        predictions[rt] = {}
                        for label, model in nets.items():
                            xs = stats[query]
                            vector = model(reg.select(xs, "4") if label == "krr_4" else xs)
                            predictions[rt][label] = fc(vector).argmax(1)
                save(path, predictions, key)
            predictions = load(path, key)
            for rt, values in predictions.items():
                for label, p in values.items():
                    estimates[rt, label, mode][query] = p
            print(g, mode, "queries", int(query.sum()), "retained", int(keep.sum()),
                  round(time.monotonic()-start, 1), flush=True)
    assert all(int(v.min()) >= 0 for v in estimates.values())
    return estimates


@torch.no_grad()
def by_image(spec, model, test, original, train):
    fc = paths.classifier(spec, "cpu").backbone.fc
    inv = reg.deletion_terms(model)
    seed = torch.Generator().manual_seed(SEED+1)
    index = torch.arange(len(train["y"]))
    for label in train["y"].unique():
        members = torch.where(train["y"] == label)[0]
        index[members] = members[torch.randperm(len(members), generator=seed)]
    rows, items = [], []
    for rt, stats in test["stats"].items():
        x = model.encode(reg.select(stats, "4"))
        near = (x@model.anchors.T).argsort(dim=1, descending=True, stable=True)[:, :50]
        baseline = torch.tensor([int(original[rt, sid]["krr_4"]) for sid in test["ids"]])
        assert torch.equal(fc(model(reg.select(stats, "4"))).argmax(1), baseline)
        pred = dict(complete=baseline)
        y = test["y"]
        ix = draws(y, n=3000)
        for count in (1, 10, 50):
            for name, removed in (("near", near), ("random", index[near])):
                value = reg.delete(model, inv, x, removed[:, :count])
                p = fc(value).argmax(1)
                pred[f"{name}_{count}"] = p
                rows.append(dict(route=rt, removed=count, mode=name, correct=int((p == y).sum()),
                                 **paired((p == y).numpy(), (baseline == y).numpy(), ix)))
        cols = {k: v.tolist() for k, v in pred.items()}
        for i, sid in enumerate(test["ids"]):
            items.append(dict(route=rt, sample=sid, label=int(y[i]), **{k: v[i] for k, v in cols.items()}))
    write_rows(DOC/"support_delete.csv", rows)
    write_rows(DOC/"support_delete_items.csv", items)


def main():
    spec = begin()
    source = read(DOC/"noise_matrix.json")
    assert source["source"] == json_hash(spec)
    train = fetch(spec, "train", "clean")
    data, test = [matrix(spec, source, 100, 180, split) for split in ("train", "test")]
    assert data["ids"] == train["ids"] and len(test["ids"]) == 2425
    model = ro.SemanticReference(reg.select(data["stats"]["clean"], "4"), train["deep"][:, 0])
    groups = partitions(model.anchors, train["y"])
    query = model.encode(reg.select(test["stats"]["clean"], "4"))
    near = (query@model.anchors.T).argsort(dim=1, descending=True, stable=True)[:, :50]
    fold, overlap = choose(near, groups)
    assert fold.bincount().numel() == K and int(fold.bincount().min()) > 0
    meta = dict(parent=json_hash(source), train=json_hash(train["ids"]), test=json_hash(test["ids"]),
                groups={k: json_hash(v.tolist()) for k, v in groups.items()}, fold=json_hash(fold.tolist()),
                assignment="clean_top50", script=sha(__file__), code=sha(clean_demo.__file__),
                reg=sha(reg.__file__), kernel=sha(ro.__file__), fit=sha(study.__file__), net=sha(study.emb.__file__),
                device="cpu", k=K, seed=SEED, seeds=list(study.SEEDS), actual=100, condition=180, layers="4")
    paths.write_once(DOC/"support_refit.json", meta)
    original = {(r["route"], r["sample"]): r for r in read_csv(DOC/"condition_items.csv") if r["actual"] == "100"}
    by_image(spec, model, test, original, train)
    estimates = run(spec, meta, train, data, test, groups, fold)
    results, details = [], []
    y = test["y"]
    ix = draws(y, n=3000)
    for rt in test["stats"]:
        cols = {}
        for label in ("krr_4", *[f"mlp_4_{s}" for s in study.SEEDS]):
            complete = torch.tensor([int(original[rt, sid][label]) for sid in test["ids"]])
            block, random = [estimates[rt, label, k] for k in ("block", "random")]
            for k, pred in (("complete", complete), ("block", block), ("random", random)):
                cols[f"{label}_{k}"] = pred.tolist()
            results.append(dict(route=rt, model=label, complete=int((complete == y).sum()), block=int((block == y).sum()),
                                random=int((random == y).sum()), block_coverage=float(overlap["block"].float().mean()),
                                random_coverage=float(overlap["random"].float().mean()),
                                **paired((block == y).numpy(), (random == y).numpy(), ix)))
        for i, sid in enumerate(test["ids"]):
            details.append(dict(route=rt, sample=sid, label=int(y[i]), fold=int(fold[i]),
                                block_coverage=int(overlap["block"][i]), random_coverage=int(overlap["random"][i]),
                                **{k: v[i] for k, v in cols.items()}))
    write_rows(DOC/"support_groups.csv", [dict(sample=sid, label=int(train["y"][i]),
                                              **{k: int(v[i]) for k, v in groups.items()})
                                         for i, sid in enumerate(train["ids"])])
    write_rows(DOC/"support_refit.csv", results)
    write_rows(DOC/"support_refit_items.csv", details)


if __name__ == "__main__":
    main()
