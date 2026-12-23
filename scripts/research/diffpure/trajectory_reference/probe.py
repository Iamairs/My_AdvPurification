"""Development-only diagnostics. Fit on clean trajectories, never on labels."""
import torch
from torch.nn import functional as F

from capture import DOC, fetch, paths, setup, source, tr, write_rows
from advpur.research.diffpure.trajectory_readout import SemanticReference

TIMES = dict(raw=[0], first=[1], mid=[2], end=[3], path=[1, 2, 3])
GROUPS = {"1": [0], "2": [1], "3": [2], "4": [3], "123": [0, 1, 2]}


def read_data():
    setup("cpu")
    spec = source()
    fc = paths.classifier(spec, "cpu").backbone.fc.eval()
    train = fetch(spec, "train", "clean")
    views = {k: fetch(spec, "val", k) for k in ("clean", "pgd")}
    clean, pgd = views.values()
    if clean["ids"] != pgd["ids"] or not torch.equal(clean["y"], pgd["y"]):
        raise ValueError("Unpaired development data")
    if set(train["ids"]).intersection(clean["ids"]):
        raise ValueError("Duplicate training and validation IDs")
    return fc, train, views


def select(stats, layers, times):
    return [tr.blocks(stats)[j][:, times] for j in layers]


def predict(train, views):
    out = {k: {"fc_"+name: v["deep"][:, times].mean(1) for name, times in TIMES.items()}
           for k, v in views.items()}
    for group, layers in GROUPS.items():
        for name, times in TIMES.items():
            ref = SemanticReference(select(train["stats"], layers, times), train["deep"][:, 0])
            for k, v in views.items():
                out[k][group+"_"+name] = ref(select(v["stats"], layers, times))
    return out


def count(mask):
    return int(mask.sum())


def describe(fc, route, refs, target, y):
    baseline = fc(refs["fc_end"]).argmax(1) == y
    for name, feat in refs.items():
        correct = fc(feat).argmax(1) == y
        yield dict(route=route, source=name, n=len(y), correct=count(correct),
                   rescued=count(~baseline & correct), spoiled=count(baseline & ~correct),
                   both_wrong=count(~baseline & ~correct),
                   cosine=round(float(F.cosine_similarity(feat, target).mean()), 6),
                   mse=round(float((feat-target).square().mean()), 6))


def agreement(fc, route, refs, y):
    pred = {k: fc(x).argmax(1) for k, x in refs.items()}
    for ref, checks in [
        ("fc_end", ["fc_first", "fc_mid"]),
        ("fc_end", ["1_path", "2_path", "3_path"]),
        ("2_path", ["1_path", "3_path"]),
        ("2_path", ["2_first", "2_mid", "2_end"]),
        ("123_path", ["fc_end"]),
    ]:
        same = torch.stack([pred[k] == pred[ref] for k in checks]).all(0)
        conf = fc(refs[ref]).topk(2).values
        order = (conf[:, 0]-conf[:, 1]).argsort(descending=True, stable=True)
        wrong = pred[ref] != y
        yield dict(route=route, source=ref, checks="+".join(checks), n=len(y),
                   agreed=count(same), agreed_wrong=count(same & wrong),
                   margin_matched_wrong=count(wrong[order[:count(same)]]),
                   disagreed_wrong=count(~same & wrong))


@torch.no_grad()
def main():
    fc, train, views = read_data()
    target, y = views["clean"]["deep"][:, 0], views["clean"]["y"]
    scores, audit = [], []
    for route, refs in predict(train, views).items():
        scores.extend(describe(fc, route, refs, target, y))
        audit.extend(agreement(fc, route, refs, y))
    write_rows(DOC/"features.csv", scores)
    write_rows(DOC/"agreement.csv", audit)
    print("Development diagnostics written to", DOC)


if __name__ == "__main__":
    main()
