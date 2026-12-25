"""Source and independent-reader accuracy, clean-image retrieval and image fidelity."""
import numpy as np

from common import DOC, read_csv, write_rows
from paired_readouts import draws
from transfer_report import interval
from local_images import PLANS, ci

METRICS = ("resnet", "mobile", "reference", "match_resnet", "match_mobile", "cos_resnet", "cos_mobile",
           "rmse", "ssim", "bright_iou", "edge_cos", "change", "linf")


def main():
    data = read_csv(DOC/"local_images_items.csv")
    scores, deltas, transitions = [], [], []
    for rt in ci.tf.ROUTES:
        group = [r for r in data if r["route"] == rt and r["method"] == "raw"]
        order = [r["sample"] for r in group]
        y = np.array([int(r["label"]) for r in group])
        assert len(set(order)) == 200 and np.all(np.bincount(y) == 20)
        ix = draws(y, n=10000)
        metrics = {}
        for name in ("raw", "ddim", "generated", *PLANS):
            subset = [r for r in data if r["route"] == rt and r["method"] == name]
            assert order == [r["sample"] for r in subset] and np.array_equal(y, [int(r["label"]) for r in subset])
            def val(k):
                col = k.replace("match_", "rank_")
                values = np.array([float(r[col]) for r in subset])
                if k in ("resnet", "mobile", "reference"):
                    return (values == y)*100.
                if k.startswith("match_"):
                    return (values == 1)*100.
                return values
            metrics[name] = {k: val(k) for k in METRICS}
            assert np.array_equal(metrics["raw"]["reference"], metrics[name]["reference"])
            scores.append(dict(route=rt, method=name, n=len(y),
                               **{k: round(float(v.mean()), 7) for k, v in metrics[name].items()}))
            correct = val("reference") > 0
            for key, mask in (("hit", correct), ("miss", ~correct)):
                for reader in ("resnet", "mobile"):
                    hit = val(reader) > 0
                    ref = metrics["raw"][reader] > 0
                    transitions.append(dict(route=rt, method=name, reference=key, reader=reader,
                                            n=int(mask.sum()), correct=int(hit[mask].sum()),
                                            rescued=int((hit & ~ref & mask).sum()), lost=int((~hit & ref & mask).sum())))
        for name in PLANS:
            for rival in ("generated", "raw"):
                for k, values in metrics[name].items():
                    diff, lo, hi = interval(values-metrics[rival][k], ix)
                    deltas.append(dict(route=rt, method=name, baseline=rival, metric=k, n=len(y),
                                       delta=diff, lo=lo, hi=hi))
        print(rt, [(r["method"], r["resnet"], r["mobile"]) for r in scores[-7:]], flush=True)
    write_rows(DOC/"local_images.csv", scores)
    write_rows(DOC/"local_images_paired.csv", deltas)
    write_rows(DOC/"local_images_transitions.csv", transitions)


if __name__ == "__main__":
    main()
