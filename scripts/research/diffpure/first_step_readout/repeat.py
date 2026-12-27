"""Audit the fixed 2501 reader under two archived random fields, and test simpler label probes."""
import math

import torch
from torch.nn import functional as F

import archives
import readouts
from readouts import s, obs, DOC
from advpur.research.diffpure import first_step_readout as op


def archived(ctx):
    parent = obs.original.metadata("val")
    finished = s.read(s.DOC/"shared_val_complete.json")
    if (parent["model"] != ctx["meta"][0]["model"] or parent["noise"] == ctx["meta"][0]["field"]
            or s.json_hash(parent) != finished["protocol"] or parent["noise_seed"] != 90000):
        raise ValueError("Check second observation field")
    ids, y = ctx["dev"]["ids"], ctx["dev"]["y"]
    parts = [obs.original.batch(parent, j) for j in range(0, len(ids), parent["batch"])]
    if ([k for p in parts for k in p["ids"]] != ids or not torch.equal(torch.cat([p["y"] for p in parts]), y)):
        raise ValueError("Second field is not paired by chip")
    return parent, finished, parts


def compare(ctx, vectors, finished, parts):
    fc, y = ctx["fc"], ctx["dev"]["y"]
    truth = vectors["clean"]["raw", 0]
    rows, differences, summary, keys = [], [], [], {}
    for case in ("clean", "pgd"):
        a, neg_a = [vectors[case][k, 2501] for k in ("mlp_full", "minus_full")]
        b, neg_b = [torch.cat([p["records"][case][k] for p in parts]) for k in ("vplus", "vminus")]
        candidates = {"a": a, "neg_a": neg_a, "b": b, "neg_b": neg_b, "paired_a": .5*(a+neg_a),
                      "paired_b": .5*(b+neg_b), "independent": .5*(a+b)}
        pred = {k: fc(v).argmax(1) for k, v in candidates.items()}
        for name, v in candidates.items():
            n = int((pred[name] == y).sum())
            target = op.retrieval(v, truth, y)
            rows.append(dict(route=case, view=name, n=len(y), hits=n, changed_from_a=int((pred[name] != pred["a"]).sum()),
                             pct=round(n*100/len(y), 5), within_top1=float(target["top1"].mean()*100),
                             mse=float((v-truth).double().square().mean()), margin=float(op.margin(fc(v), y).mean())))
            if name in ("b", "paired_b"):
                if n != finished["hits"][case]["single" if name == "b" else "pair2"]:
                    raise ValueError("Prior reader counts changed")
        for a1, a2 in (("a", "b"), ("a", "neg_a"), ("b", "neg_b"), ("paired_a", "paired_b")):
            s1, s2 = candidates[a1], candidates[a2]
            err1, err2 = s1-truth, s2-truth
            differences.append(dict(route=case, first=a1, second=a2, n=len(y),
                               changed=int((pred[a1] != pred[a2]).sum()),
                               both_correct=int(((pred[a1] == y) & (pred[a2] == y)).sum()),
                               paired_distance=float((s1-s2).square().sum(1).mean()),
                               prediction_cosine=float(F.cosine_similarity(s1, s2).mean()),
                               error_cosine=float(F.cosine_similarity(err1, err2).mean())))
        hit_matrix = torch.stack([pred[k] == y for k in ("a", "neg_a", "b", "neg_b")])
        counts = torch.bincount(hit_matrix.sum(0), minlength=5).tolist()
        agree = torch.stack([pred[k] == pred["a"] for k in ("neg_a", "b", "neg_b")]).all(0)
        keys[case] = pred
        for num, count in enumerate(counts):
            summary.append(dict(route=case, correct_out_of_four=num, count=count,
                                unanimous=int(((hit_matrix.sum(0) == num) & agree).sum())))
    return rows, differences, summary, keys


def label_probes(ctx):
    # Explicit supervised diagnostic. Only the training partition supplies the fitting labels.
    train = ctx["train"]
    view_to_fit = dict(raw=ctx["control"]["raw"], gaussian_plus=ctx["control"]["gaussian"],
                       first_plus=train["observed"])
    y, labels = ctx["dev"]["y"], train["y"]
    results = []
    for name, features in view_to_fit.items():
        def prepare(input_):
            return readouts.probes.STUDY.emb.standardize(features, input_)/math.sqrt(features.size(1))
        z = prepare(features)
        centers = torch.stack([z[labels == k].mean(0) for k in range(10)])
        target = F.one_hot(labels, 10).float()
        for case in obs.ROUTES:
            q = prepare(ctx["stats"][case][name])
            scores = {"centroid": F.normalize(q)@F.normalize(centers).T,
                      "linear_labels": s.dual.reg.ridge(z, target, q, readouts.RIDGE)}
            for method, matrix in scores.items():
                correct = matrix.argmax(1) == y
                results.append(dict(route=case, view=name, method=method, n=len(y), hits=int(correct.sum()),
                                    pct=round(float(correct.double().mean()*100), 5)))
    return results


@torch.no_grad()
def main():
    ctx = readouts.context()
    parent, finished, parts = archived(ctx)
    rows, pairs, counts, keys = compare(ctx, readouts.obtain(ctx), finished, parts)
    summary = label_probes(ctx)
    ids, y = ctx["dev"]["ids"], ctx["dev"]["y"]
    predictions = [dict(route=route, sample=sid, label=int(y[i]), **{k: int(v[i]) for k, v in p.items()})
                   for route, p in keys.items() for i, sid in enumerate(ids)]
    for name, values in (("fields", rows), ("fields_paired", pairs), ("field_counts", counts),
                         ("fields_items", predictions), ("labels", summary)):
        s.write_rows(DOC/f"{name}.csv", values)
    s.paths.write_once(DOC/"repeat.json", dict(stage="development post hoc evaluation",
                       source=s.json_hash(s.read(DOC/"readouts.json")), history=s.json_hash(parent),
                       noise_a=obs.SEED, noise_b=parent["noise_seed"], history_digest=parent["noise"],
                       code=s.signatures(__file__, readouts.__file__, op.__file__, obs.original.__file__)))
    print("verified both fields, 413 validation images per route")


if __name__ == "__main__":
    main()
