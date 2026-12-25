"""Cross-model gains, using exactly the same item, source classifier and downstream target."""
import numpy as np

from common import DOC, read_csv, write_rows
from paired_readouts import draws, paired


def main():
    old = {(r["level"], r["route"], r["sample"]): r for r in read_csv(DOC/"swap_items.csv")}
    current = read_csv(DOC/"condition_swap_items.csv")
    scores = {(r["route"], r["model"]): int(r["correct"]) for r in read_csv(DOC/"condition_swap.csv")}
    counts = []
    for route in sorted(set(r["route"] for r in current)):
        data = [r for r in current if r["route"] == route]
        assert len(data) == len(set(r["sample"] for r in data)) == 2425
        labels = [r["label"] for r in data]
        ix = draws(np.asarray(labels), n=5000)
        def hits(name, source="100_180"):
            if source == "100_180":
                group = data
            else:
                group = [old[source, route, r["sample"]] for r in data]
                assert [r["label"] for r in group] == labels
            vec = np.array([r[name] == r["label"] for r in group])
            if source == "100_180":
                assert int(vec.sum()) == scores[route, name]
            return vec
        for model in ("res_res", "res_mob", "mob_res", "mob_mob"):
            first = model+"_123"
            for item, src in ((first, "180"), (first, "220"), (model+"_4", "100_180"),
                              (model+"_1234", "100_180")):
                counts.append(dict(route=route, model=first, source=src, baseline=item,
                                   **paired(hits(first), hits(item, src), ix)))
    write_rows(DOC/"condition_swap_paired.csv", counts)


if __name__ == "__main__":
    main()
