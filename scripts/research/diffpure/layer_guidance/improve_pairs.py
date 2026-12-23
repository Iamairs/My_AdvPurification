"""Separate changes in the reference from changes caused by reading the edited endpoint."""
import numpy as np

from experiment import DOC, write_rows
from improve_bank import DEST
from improve_audit import index
from summarize_adaptive import matched


def main():
    key = ["sample", "route"]
    prior = index(DOC/"fixed_predictions.csv", key)
    original = index(DEST/"fixed_images.csv", key)
    reduced = index(DEST/"shrink_images.csv", key)
    witness = index(DEST/"witness_images.csv", key)
    summary, groups = [], []
    for route in ("clean", "pgd", "aa", "witness"):
        rows = []
        for pair, r in witness.items():
            if pair[1] != route:
                continue
            s = reduced[pair]
            if any(r[k] != s[k] for k in ("label", "continuous")):
                raise ValueError("Replayed baseline mismatch")
            row = {k: int(r[k] == r["label"]) for k in ("selected", "ddim", "continuous")}
            row.update(shrink=int(s["shrink"] == r["label"]), weight=float(s["weight"]))
            if route != "witness":
                f, p = original[pair], prior[pair]
                if (f["selected_new"] != r["continuous"] or f["selected"] != r["selected"]
                        or f["ddim"] != p["ddim"] or p["label"] != r["label"]):
                    raise ValueError("Fixed predictions mismatch")
                row["raw"] = int(p["raw"] == r["label"])
                row["old"] = int(f["original_constant"] == r["label"])
                row["rms"] = row["weight"] * float(f["selected_new_rms"])
            rows.append(row)
        new = [r["shrink"] for r in rows]
        for ref in ("raw", "ddim", "old", "selected", "continuous"):
            if ref in rows[0]:
                baseline = [r[ref] for r in rows]
                summary.append(dict(route=route, ref=ref, before=sum(baseline), after=sum(new),
                                    rms=np.mean([r["rms"] for r in rows]) if "rms" in rows[0] else "",
                                    **matched(new, baseline)))
        for ddim in (0, 1):
            for selected in (0, 1):
                subset = [r for r in rows if r["ddim"] == ddim and r["selected"] == selected]
                if subset:
                    groups.append(dict(route=route, ddim=ddim, selected=selected, n=len(subset),
                                  mean_weight=np.mean([r["weight"] for r in subset]),
                                  continuous=sum(r["continuous"] for r in subset),
                                  shrink=sum(r["shrink"] for r in subset)))
    write_rows(DEST/"shrink_pairs.csv", summary)
    write_rows(DEST/"shrink_groups.csv", groups)


if __name__ == "__main__":
    main()
