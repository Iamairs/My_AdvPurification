"""Resolve image distortion into clean drift and paired sensitivity."""

from score import torch, ds, load, variants, FIXED
from summarize import DOC, read, save
from observe import CASES


def inspect(case, level):
    info, get = load(case, level)
    protocol, results = read(DOC / "results" / f"{case}_{level}.json.gz")
    assert info == protocol
    clean = variants(get(0), info["sigma"], FIXED[level])[0]
    x = clean["raw"]

    def dot(u, v):
        return (u * v).flatten(1).mean(1) * 255**2

    for i, route in enumerate(info["routes"][1:], 1):
        views, _ = variants(get(i), info["sigma"], FIXED[level])
        target = x - views["raw"]
        for name, y in views.items():
            ref = clean[name]
            drift = ref - x
            affected = y - ref
            mse = dot(y - x, y - x)
            bias, sensitivity, cross = (
                dot(drift, drift),
                dot(affected, affected),
                2 * dot(drift, affected),
            )
            torch.testing.assert_close(mse, bias + sensitivity + cross, atol=0.001, rtol=1.0e-5)
            archived = torch.tensor(results[route]["views"][name]["rmse"])
            torch.testing.assert_close(mse.sqrt(), archived, atol=0.003, rtol=1.0e-4)
            step = y - views["raw"]
            den = (dot(step, step) * dot(target, target)).sqrt()
            valid = den > 0
            cos = dot(step, target)[valid] / den[valid]
            yield dict(
                case=f"{case}_{level}",
                route=route,
                method=name,
                n=len(x),
                mse=float(mse.mean()),
                clean_drift=float(bias.mean()),
                paired_change=float(sensitivity.mean()),
                cross=float(cross.mean()),
                n_angle=int(valid.sum()),
                cosine=float(cos.mean()) if valid.any() else "",
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    seen = set()
    rows = []
    for case, levels in CASES.items():
        first = None
        for level in levels:
            info, _ = load(case, level)
            if first is None:
                first = set(info["ids"])
                assert not first.intersection(seen)
                seen.update(first)
            assert first == set(info["ids"])
            rows.extend(inspect(case, level))
            print(case, level, "verified", len(rows), flush=True)
    save("decomposition", rows)
