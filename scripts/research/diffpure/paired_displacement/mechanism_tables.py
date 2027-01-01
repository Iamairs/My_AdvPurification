"""Reproduce the main tables from compact per-image files without any model."""

from summarize import DOC, save, read, np, interval


def weights(y):
    rng = np.random.default_rng(20270101)
    w = np.zeros((5000, len(y)), float)
    balanced = np.zeros(len(y))
    for label in range(10):
        ix = np.flatnonzero(y == label)
        n = len(ix)
        assert n >= 5
        w[:, ix] = rng.multinomial(n, [1 / n] * n, size=len(w))
        balanced[ix] = 0.1 / n
    return w / len(y), balanced


COUNTS = {
    "correct",
    "lost",
    "recover",
    "joint",
    "closer",
    "better_all",
    "clean_spoilt",
    "gain",
    "loss",
    "both_vs_wide",
}


def aggregate(seed, tables):
    info, pack = read(DOC / "mechanism" / f"{seed}.json.gz")
    y = np.array(info["labels"])
    w, b = weights(y)
    clean = pack["clean"]["views"]
    nets = list(clean["raw"]["pred"])
    routes = info["routes"][1:]
    groups = dict(
        clean=[("clean", n) for n in nets],
        source=[(k, k.split("/")[0]) for k in routes],
        other=[(k, n) for k in routes for n in nets if n != k.split("/")[0]],
    )
    for r in ("resnet18", "vit_tiny_patch16"):
        groups[r] = [v for v in groups["source"] if v[1] == r]
    if pack[routes[0]]["directions"]:
        directions = {}
        for route in routes:
            for name, stats in pack[route]["directions"].items():
                directions.setdefault(name, []).append((pack[route]["direction_ids"], stats))
                tables["direction"].append(
                    dict(
                        route=route,
                        method=name,
                        n=len(stats["cos"]),
                        **{k: float(np.mean(v)) for k, v in stats.items()},
                    )
                )
        for name, items in directions.items():
            tables["direction"].append(
                dict(
                    route="main",
                    method=name,
                    n=sum(len(ids) for ids, _ in items),
                    **{k: float(np.mean(np.concatenate([v[k] for _, v in items]))) for k in items[0][1]},
                )
            )
            for metric in ("cos", "fraction", "better"):
                sums = np.zeros(len(y))
                counts = np.zeros(len(y))
                for ids, stats in items:
                    sums[ids] += stats[metric]
                    counts[ids] += 1
                mean = float(sums.sum() / counts.sum())
                draws = np.einsum("ij,j->i", w, sums) / np.einsum("ij,j->i", w, counts)
                lo, hi = map(float, np.quantile(draws, [0.025, 0.975]))
                tables["direction_ci"].append(dict(method=name, metric=metric, mean=mean, lo=lo, hi=hi))
    values = {}

    def row(group, key, name, n, av):
        return dict(
            seed=seed,
            group=group,
            reader=key,
            method=name,
            n=n,
            balanced_acc=float(b @ av["acc"]),
            **{k: round(float(v.mean()) * n) if k in COUNTS else float(v.mean()) for k, v in av.items()},
        )

    for key, obs in pack.items():
        raw = obs["views"]["raw"]
        wide = obs["views"]["wide"]
        for name, item in obs["views"].items():
            for net in nets:
                pred = np.array(item["pred"][net]) == y
                base = np.array(clean["raw"]["pred"][net]) == y
                source = np.array(raw["pred"][net]) == y
                ok = np.array(wide["pred"][net]) == y
                lost = base & ~source
                data = {k: np.asarray(v) for k, v in item.items() if k != "pred"}
                closer = data["rmse"] < raw["rmse"]
                all_four = (
                    closer
                    & (data["ssim"] > raw["ssim"])
                    & (data["edge_cos"] > raw["edge_cos"])
                    & (data["bright_iou"] > raw["bright_iou"])
                )
                data.update(
                    acc=100.0 * pred,
                    correct=pred,
                    lost=lost,
                    recover=lost & pred,
                    joint=lost & pred & closer,
                    closer=closer,
                    better_all=all_four,
                    clean_spoilt=base & ~pred if key == "clean" else np.zeros_like(base),
                    gain=~ok & pred,
                    loss=ok & ~pred,
                    both_vs_wide=(data["rmse"] < wide["rmse"]) & (data["ssim"] > wide["ssim"]),
                )
                values[key, net, name] = data
                tables["detail"].append(row(key, net, name, len(y), data))
    for group, pairs in groups.items():
        all_methods = {}
        for name in clean:
            items = [values[k, r, name] for k, r in pairs]
            avg = {m: np.stack([v[m] for v in items]).mean(0) for m in items[0]}
            all_methods[name] = avg
            tables["overall"].append(row(group, "all", name, len(y) * len(items), avg))
        for treatment in ("wide", "candidate"):
            for name in clean:
                if name == treatment:
                    continue
                for metric in ("acc", "rmse", "ssim", "bright_iou", "edge_cos", "lowpass"):
                    delta = all_methods[treatment][metric] - all_methods[name][metric]
                    mean, lo, hi = interval(delta, w)
                    tables["paired"].append(
                        dict(
                            seed=seed,
                            group=group,
                            method=treatment,
                            ref=name,
                            metric=metric,
                            delta=mean,
                            lo=lo,
                            hi=hi,
                        )
                    )


if __name__ == "__main__":
    tables = {k: [] for k in ("direction", "direction_ci", "detail", "overall", "paired")}
    for seed in (185010, 195010):
        aggregate(seed, tables)
    for name, rows in tables.items():
        save("mechanism/" + name, rows)
