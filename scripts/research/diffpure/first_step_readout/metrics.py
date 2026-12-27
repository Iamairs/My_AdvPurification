"""Evaluate the frozen readouts after training, keeping testing, development and seeds separate."""
from collections import defaultdict

import numpy as np
import torch

import archives
import readouts
from readouts import s, obs, DOC
from advpur.research.diffpure import first_step_readout as op

COMPARE = [
    ("mlp_full", "first_plus"), ("mlp_full", "scale"), ("mlp_full", "linear"),
    ("mlp_full", "linear_mean"), ("mlp_full", "mlp_gaussian"), ("mlp_full", "mlp_raw"),
    ("mlp_full", "mlp_means"), ("mlp_full", "mlp_std"), ("mlp_full", "mlp_within"),
    ("mlp_full", "mlp_center"), ("mlp_full", "mlp_shuffle"), ("pair_full", "mlp_full"),
    ("pair_full", "minus_full"), ("pair_gaussian", "mlp_gaussian"),
]


def audit(ctx, vectors):
    fc, targets = ctx["fc"], ctx["dev"]["y"]
    ids = ctx["dev"]["ids"]
    truth = vectors["clean"]["raw", 0]
    basis = op.decision_basis(fc.weight)
    if basis.shape != (512, 9):
        raise ValueError("Check linear head")
    clean_scores = fc(truth)
    records, items, checks, labels, diagnostics = [], [], [], [], []
    idx = archives.draws(targets.numpy())
    for route, group in vectors.items():
        by_method = defaultdict(list)
        for (method, seed), prediction in group.items():
            reference = vectors["clean"][method, seed]
            logits = fc(prediction)
            decision = logits.argmax(1)
            correct = decision == targets
            margin = op.margin(logits, targets)
            if not torch.equal(correct, margin > 0):
                raise ValueError("Tied top scores")
            retrieval = op.retrieval(prediction, truth, targets)
            total, parallel, perpendicular = op.portions(prediction, truth, basis)
            # Restore every non-discriminative component from the clean feature. Logit differences cannot change.
            reconstructed = truth.double() + op.project(prediction-truth.double(), basis)
            diff = (prediction.double()-reconstructed) @ fc.weight.double().T
            torch.testing.assert_close(diff-diff.mean(1, keepdim=True), torch.zeros_like(diff), rtol=0, atol=1e-10)
            projected = torch.nn.functional.linear(reconstructed, fc.weight.double(), fc.bias.double())
            if not torch.equal(projected.argmax(1), decision):
                raise ValueError("Unexpected change under exact nullspace projection")
            row = dict(route=route, method=method, seed=seed, n=len(targets),
                       hits=int(correct.sum()), top1=float(retrieval["top1"].sum()), margin=float(margin.mean()),
                       cosine=float(retrieval["cosine"].mean()), gap=float(retrieval["gap"].mean()),
                       rank=float(retrieval["rank"].mean()), within_r2=op.clean_fraction(prediction, truth, targets),
                       between=op.centered_fraction(prediction, targets),
                       paired_drift=op.drift(prediction, reference),
                       change=int((decision != fc(reference).argmax(1)).sum()),
                       feature_mse=float(total.mean()/512), decision_sq=float(parallel.mean()),
                       invisible_sq=float(perpendicular.mean()), decision_fraction=float(parallel.sum()/total.sum().clamp_min(1e-10)),
                       matches_teacher=int((decision == clean_scores.argmax(1)).sum()))
            records.append(row)
            per = dict(hits=correct.double(), top1=retrieval["top1"], margin=margin.double())
            by_method[method].append(per)
            if seed not in (0, 2501):
                continue
            for k, label in enumerate(ctx["spec"]["classifier"]["classes"]):
                mask = targets == k
                labels.append(dict(route=route, method=method, seed=seed, label=k, name=label, n=int(mask.sum()),
                                   predicted=int((decision == k).sum()), hits=int(correct[mask].sum()),
                                   margin=round(float(margin[mask].mean()), 6)))
            for i, sid in enumerate(ids):
                items.append(dict(sample=sid, route=route, label=int(targets[i]), method=method, seed=seed,
                                  prediction=int(decision[i]), margin=round(float(margin[i]), 6),
                                  cosine=round(float(retrieval["cosine"][i]), 7),
                                  rank=float(retrieval["rank"][i]), top1=float(retrieval["top1"][i]),
                                  decision_sq=round(float(parallel[i]), 7), invisible_sq=round(float(perpendicular[i]), 7)))
        for a, b in COMPARE:
            for score in ("hits", "top1", "margin"):
                def values(name):
                    return torch.stack([x[score] for x in by_method[name]]).mean(0).numpy()
                scale = 1 if score == "margin" else 100
                checks.append(dict(route=route, method=a, baseline=b, score=score,
                                   n=len(ids), **archives.diff(scale*values(a), scale*values(b), idx)))
        for name in ("mlp_full", "first_plus", "mlp_center", "mlp_within", "pair_full"):
            seed = 0 if name == "first_plus" else 2501
            v = group[name, seed]
            w = fc(v)
            cos = torch.nn.functional.cosine_similarity(v, truth)
            hit = w.argmax(1) == targets
            for status, mask in (("hit", hit), ("miss", ~hit)):
                if mask.any():
                    diagnostics.append(dict(route=route, method=name, set=status, n=int(mask.sum()),
                                            cosine=float(cos[mask].mean()), min_cosine=float(cos[mask].min()),
                                            max_cosine=float(cos[mask].max()), margin=float(op.margin(w, targets)[mask].mean())))
    return records, checks, items, labels, diagnostics


def aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["route"], row["method"]].append(row)
    result = []
    for (route, name), group in grouped.items():
        if sorted(row["seed"] for row in group) not in ([0], list(readouts.SEEDS)):
            raise ValueError("Unpaired initialization controls")
        n = group[0]["n"]
        means = {k: round(float(np.mean([row[k] for row in group])), 8)
                 for k in group[0] if k not in ("route", "method", "seed", "n")}
        result.append(dict(route=route, method=name, n=n, seeds=len(group),
                           pct=round(100*means["hits"]/n, 5), within_top1=round(100*means["top1"]/n, 5), **means))
    return result


@torch.no_grad()
def main():
    ctx = readouts.context()
    vectors = readouts.obtain(ctx)
    rows, checks, items, labels, diagnostics = audit(ctx, vectors)
    summary = aggregate(rows)
    for file, values in (("by_seed", rows), ("differences", checks), ("items", items),
                         ("classes", labels), ("hit_miss", diagnostics), ("scores", summary)):
        s.write_rows(DOC/f"{file}.csv", values)
    s.paths.write_once(DOC/"scoring.json", dict(stage="development post hoc evaluation",
                       source=s.json_hash(s.read(DOC/"readouts.json")), classes=ctx["spec"]["classifier"]["classes"],
                       seed=archives.SEED, repetitions=5000, code=s.signatures(__file__, op.__file__, archives.__file__)))
    for row in summary:
        if row["route"] == "pgd":
            print(row["method"], row["pct"], "within retrieval", row["within_top1"],
                  "margin", round(row["margin"], 3), "R2", round(row["within_r2"], 3), flush=True)


if __name__ == "__main__":
    main()
