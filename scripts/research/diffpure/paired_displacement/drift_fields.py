"""Separate systematic reconstruction error and field variance on matching chips."""

from drift_score import load, SEEDS, ds, torch
from summarize import np, save, interval, weights


def contributions(a, b, x):
    # For two conditionally independent reconstructions, E[e1 e2] = bias^2.
    e, f = (255 * (u - x) for u in (a, b))
    return dict(mse=0.5 * (e.square() + f.square()), bias=e * f, variance=0.5 * (e - f).square())


def regions(z, x):
    high = ds.image_measures.bright(x)
    flat = z.flatten(1)
    return dict(
        all=flat.mean(1),
        bright=(flat * high).sum(1) / high.sum(1),
        rest=(flat * ~high).sum(1) / (~high).sum(1),
    )


def run():
    info, get = load(SEEDS[0], "cpu")
    second, repeat = load(SEEDS[1], "cpu")
    assert info["ids"] == second["ids"] and info["routes"][:7] == second["routes"]
    w = weights(np.array(info["labels"]))
    values = {}
    for i, route in enumerate(second["routes"]):
        left, right = get(i), repeat(i)
        torch.testing.assert_close(left["raw"], right["raw"], rtol=0, atol=0)
        if i == 0:
            x = left["raw"]
        for name in right:
            for term, v in contributions(left[name], right[name], x).items():
                for band, row in regions(v, x).items():
                    values.setdefault(("main" if i else "clean", name, band, term), []).append(
                        row.numpy()
                    )
    rows = []
    for (group, name, band, term), data in values.items():
        arr = np.array(data, dtype=float).mean(0)
        ref = np.array(values[group, "wide", band, term], dtype=float).mean(0)
        diff, lo, hi = interval(arr - ref, w)
        rows.append(
            dict(
                group=group,
                method=name,
                band=band,
                term=term,
                mean=float(arr.mean()),
                vs_wide=diff,
                lo=lo,
                hi=hi,
            )
        )
    save("drift/fields", rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
