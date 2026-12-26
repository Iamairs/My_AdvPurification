"""What is lost by removing identity while preserving class? Validation counterfactuals only."""
import numpy as np

import tables


def summarize():
    dest = tables.DOC/"dev_reference"
    keys = ("res", "other")
    measures = (*tables.METRICS, "res_gap", "other_gap", "linf")
    output, tags, columns = [], [], []
    ids = None
    for name in ("external", "feature", "feedback"):
        current, values = tables.collect(dest/name/"items.csv", keys, n=413, metrics=measures)
        if ids is None:
            ids = current
            y = np.array([label for sid, label in ids])
        if ids != current:
            raise ValueError("Unmatched instances")
        for rt in ("clean", "pgd", "old"):
            src = "other" if rt == "old" else "res"
            for model in (("local", "short", "both") if name == "external" else ("internal",)):
                original = values[rt, model+"_own"]
                a = original[src] == y
                for cond in ("own", "within", "between", "class_mean", "center", "oracle"):
                    alternate = values[rt, model+"_"+cond]
                    b = alternate[src] == y
                    sig = dict(model=name, method=model, route=rt, source=cond, reader=src, n=len(y))
                    output.append(dict(**sig, correct=int(b.sum()), preserved=int((a & b).sum()),
                                       lost=int((a & ~b).sum()), gained=int((~a & b).sum()),
                                       gap=round(alternate[src+"_gap"].mean(), 6),
                                       **{k: round(alternate[k].mean(), 6) for k in measures[:7]}))
                    if cond == "own":
                        continue
                    for k in ("accuracy", "gap", "rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse"):
                        if k == "accuracy":
                            change = (a*1.-b*1.)*100
                        else:
                            field = src+"_gap" if k == "gap" else k
                            change = original[field]-alternate[field]
                        improved = -change if k.endswith("rmse") else change
                        tags.append(dict(**sig, metric=k, difference="own_minus_source",
                                         better=int((improved > 0).sum()), worse=int((improved < 0).sum())))
                        columns.append(change)
    weights = tables.paired_weights(y)
    tables.write(dest/"comparison.csv", output)
    tables.write(dest/"paired.csv", tables.effects(tags, columns, weights))


if __name__ == "__main__":
    summarize()
