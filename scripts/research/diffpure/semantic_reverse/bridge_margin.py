"""On the very same damaged chips and reader, compare its own and the other source."""
import numpy as np

import bridge_tables as tables
from bridge_tables import n, avg, write, pilot

ORDER = {"res": ("pgd", "old"), "other": ("old", "pgd"), "mob": ("pgd", "old")}
METHODS = ("raw", "base", "B", "C", "D", "E", "B_fit", "C_fit", "D_fit", "E_fit", "fresh", "legacy")


def compare(y, data):
    matched, pairs, errors = [], [], []
    for r, routes in ORDER.items():
        clean = data["clean", "raw"]
        injured = {rt: (clean[r] == y) & (data[rt, "raw"][r] != y) &
                   (data[rt, "raw"]["changed"] == 1) for rt in routes}
        common = injured[routes[0]] & injured[routes[1]]
        if not common.any():
            raise ValueError(f"No common errors for {r}")
        draws = pilot.bootstrap(y[common])
        for method in METHODS:
            margins = []
            for rt in routes:
                before, after = data[rt, "raw"], data[rt, method]
                v = tables.measures(y, clean, before, after)[r]
                d = injured[rt]
                same = before[r] == after[r]
                gap = after[r+"_gap"]
                lift = gap-before[r+"_gap"]
                errors.append(dict(route=rt, reader=r, method=method, n=len(y), raw_wrong=n(before[r] != y),
                                   same_wrong=n(same & (before[r] != y)), damaged=n(d), same_on_damaged=n(same & d),
                                   repaired=n(v["repaired"]), strict=n(v["strict"]), gap=avg(gap[d]),
                                   gain=avg(lift[d]), gap_median=round(float(np.median(gap[d])), 7),
                                   gap_max=round(float(gap[d].max()), 7)))
                matched.append(dict(route=rt, reader=r, method=method, n=n(common),
                                    same_wrong=n(same & common), repaired=n(v["repaired"] & common),
                                    strict=n(v["strict"] & common), gap=avg(gap[common]), gain=avg(lift[common]),
                                    gap_median=round(float(np.median(gap[common])), 7),
                                    gap_max=round(float(gap[common].max()), 7)))
                margins.append(dict(gap=gap[common], gain=lift[common], repaired=100*v["repaired"][common],
                                    strict=100*v["strict"][common]))
            for k in margins[0]:
                diff = margins[0][k]-margins[1][k]
                pairs.append(dict(route=routes[0], baseline=routes[1], reader=r, method=method, n=n(common),
                                  metric=k, **pilot.interval(diff, draws)))
    write("wrong_class", errors)
    write("same_chips", matched)
    write("same_chips_paired", pairs)


if __name__ == "__main__":
    _, y, data, _, _, _ = tables.paired_input()
    compare(y, data)
