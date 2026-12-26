"""Verify endpoint predictions and compare full displacements with equal-RMS controls."""
import numpy as np

import cross_reader as cross
import matched_energy as run
import study as s
import tables


def summary():
    dest = run.DEST
    meta, done = [s.read(dest/(k+".json")) for k in ("protocol", "complete")]
    if (done["protocol"] != s.json_hash(meta) or set(done["hashes"]) != set(cross.ROUTES[1:])
            or meta["pairs"] != [list(p) for p in run.PAIRS] or meta["rates"] != list(run.RATES)
            or meta["code"]["matched_energy"] != s.sha(run.__file__)):
        raise ValueError("Invalid matched replay protocol")
    ids, archive = cross.resolve(["foundation", *run.GROUPS])
    y = np.asarray([a for _, a in ids])
    weights = tables.paired_weights(y)
    clean = archive["clean", "raw"]
    rows, fractions, tags, columns, verified = [], [], [], [], 0
    for route, checksum in done["hashes"].items():
        path = dest/(route+".csv")
        if s.sha(path) != checksum:
            raise ValueError("Unmatched score table")
        current, values = tables.collect(path, ("predicted",), metrics=("rms", "rmse", "linf", "cosine", "gap"))
        if current != ids or len(values) != len(run.RATES)+2*len(run.PAIRS):
            raise ValueError("Changed matched query set")
        raw = archive[route, "raw"]
        reader = route.split("8_")[0]
        changed = raw["rmse"] > 1e-5
        eligible = changed & (clean[reader] == y) & (raw[reader] != y)
        if not eligible.any():
            raise ValueError("No damaged queries")
        def verify(v, ref, mask):
            nonlocal verified
            if (not np.array_equal(v["predicted"][mask], ref[reader][mask])
                    or not np.allclose(v["gap"][mask], ref[reader+"_gap"][mask], rtol=2e-6, atol=1e-5)):
                raise ValueError("Unequal reader decisions on identical images")
            verified += int(mask.sum())
        for i, rate in enumerate(run.RATES):
            v = values[route, f"truth_{i}"]
            correct = v["predicted"] == y
            if i in (0, 10):
                verify(v, clean if i == 10 else raw, np.ones_like(eligible))
            if (not np.allclose(v["rmse"], (1-rate)*raw["rmse"], rtol=0, atol=3e-5)
                    or not np.allclose(v["rms"], rate*raw["rmse"], rtol=0, atol=3e-5)):
                raise ValueError("Interpolation is off the registered segment")
            fractions.append(dict(route=route, fraction=rate, n=len(y), correct=int(correct.sum()),
                                  damaged=int(eligible.sum()), restored=int((correct & eligible).sum()),
                                  recovered_pct=round(100*float(correct[eligible].mean()), 6),
                                  median_gap=round(float(np.median(v["gap"][eligible])), 7),
                                  rmse=round(float(v["rmse"].mean()), 7)))
        for key, a, b in run.PAIRS:
            u, v = values[route, key+"_left"], values[route, key+"_right"]
            original_a, original_b = archive[route, a], archive[route, b]
            r, t = original_a["displacement"], original_b["displacement"]
            if (max(u["linf"].max(), v["linf"].max()) > 8.001 or not np.allclose(u["rms"], v["rms"], atol=3e-5)
                    or not np.allclose(u["rms"], np.minimum(r, t), atol=3e-5)):
                raise ValueError("Edits were not matched in magnitude")
            verify(u, original_a, r+1e-5 < t)
            verify(v, original_b, t+1e-5 < r)
            contrasts = {}
            for variant, method, whole, matched in (("left", a, original_a, u), ("right", b, original_b, v)):
                full, equal = whole[reader] == y, matched["predicted"] == y
                rows.append(dict(route=route, comparison=key, side=variant, method=method, n=len(y),
                                 damaged=int(eligible.sum()), changed=int(changed.sum()),
                                 shortened=int((whole["displacement"] > matched["rms"]+1e-5).sum()),
                                 rms=round(float(whole["displacement"].mean()), 6),
                                 matched_rms=round(float(matched["rms"].mean()), 6),
                                 cos=round(float(matched["cosine"][changed].mean()), 7),
                                 rmse=round(float(whole["rmse"].mean()), 6),
                                 matched_rmse=round(float(matched["rmse"].mean()), 6),
                                 full=int(full.sum()), matched=int(equal.sum()),
                                 recovered=int((full & eligible).sum()), matched_recovered=int((equal & eligible).sum())))
                contrasts[variant] = dict(full=full.astype(float)*100, matched=equal.astype(float)*100,
                                          rmse=whole["rmse"], matched_rmse=matched["rmse"])
            for metric, left in contrasts["left"].items():
                right = contrasts["right"][metric]
                delta = left-right
                positive = -delta if metric.endswith("rmse") else delta
                tags.append(dict(route=route, comparison=key, method=a, baseline=b, metric=metric,
                                 better=int((positive > 0).sum()), worse=int((positive < 0).sum()), n=len(y)))
                columns.append(delta)
    pairs = tables.effects(tags, columns, weights)
    tables.write(dest/"overview.csv", rows)
    tables.write(dest/"fractions.csv", fractions)
    tables.write(dest/"paired.csv", pairs)
    names = ("overview", "fractions", "paired")
    hashes = {k: s.sha(dest/(k+".csv")) for k in names}
    s.paths.write_once(dest/"verified.json", dict(archive=s.json_hash(done), verified=verified,
                       analysis=s.sha(__file__), n=len(y), hashes=hashes))
    print("verified exact endpoint and smaller-edit predictions", verified, flush=True)


if __name__ == "__main__":
    summary()
