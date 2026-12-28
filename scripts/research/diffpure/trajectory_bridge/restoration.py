"""Decompose image changes relative to the original and audit joint outcomes on fixed inputs."""
from __future__ import annotations

import argparse
import numpy as np

import contrasts as ct
import pair_tables as pt


def geometry(before, after, change):
    """Split the squared correction into projection onto the true displacement plus the orthogonal part.

    Per-sample RMS values use the same inner-product normalization. No original is used at inference.
    """
    r, e, c = [np.asarray(x, dtype=np.float64) for x in (before, after, change)]
    if not (r.shape == e.shape == c.shape and np.isfinite([r, e, c]).all()):
        raise ValueError("Unpaired image errors")
    if np.any(np.minimum(np.minimum(r, e), c) < 0):
        raise ValueError("Negative gray-level RMS")
    keep = r > 1e-5
    scale = np.maximum(1., np.maximum(r, e))
    if np.any(np.maximum(np.abs(r-e)-c, c-r-e) > 5e-6*scale):
        raise ValueError("Incompatible image distances")
    r, e, c = (v[keep] for v in (r, e, c))
    projection = .5*(r*r+c*c-e*e)/(r*r)
    orthogonal = c*c-(projection*r)**2
    if np.any(orthogonal < -2e-5*np.maximum(1., np.maximum(c*c, r*r))):
        raise ValueError("Negative orthogonal energy")
    parallel = (r*(1-projection))**2
    if not np.allclose(parallel+orthogonal, e*e, atol=1e-8, rtol=1e-9):
        raise ValueError("Inconsistent projection decomposition")
    return dict(n=int(keep.sum()), raw_mse=pt.avg(r*r), moved_mse=pt.avg(c*c), out_mse=pt.avg(e*e),
                projected=pt.avg(projection), residual_parallel=pt.avg(parallel),
                introduced_orthogonal=pt.avg(orthogonal), improved=pt.yes(e < r),
                toward=pt.yes(projection > 0), toward_but_worse=pt.yes((projection > 0) & (e > r)))


def breakdown(item, raw, reader):
    masks = pt.measures(item, raw)
    base = masks[reader]
    gate = base["repaired"] & (item[reader+"_cos"] > raw[reader+"_cos"])
    flags = {k: item[k] > raw[k] if k == "ssim" else item[k] < raw[k] for k in pt.KEYS}
    count = np.stack(list(flags.values())).sum(0)
    if not np.array_equal(gate & (count == 5), base["strict"]):
        raise ValueError("Strict gate mismatch")
    return dict(damaged=pt.yes(base["damaged"]), repaired=pt.yes(base["repaired"]), cosine=pt.yes(gate),
                strict=pt.yes(base["strict"]), all_five=pt.yes(masks["five"]),
                **{"pass_"+k: pt.yes(v & gate) for k, v in flags.items()},
                **{"only_miss_"+k: pt.yes((~v) & (count == 4) & gate) for k, v in flags.items()},
                **{"passes_"+str(i): pt.yes(gate & (count == i)) for i in range(6)})


def same_image(now, clean, reference, weights):
    """Measure shared benefits and collateral errors on one fixed ResNet-origin image per chip."""
    source = now["res"]
    def external(kind):
        return np.stack([now[r][kind] for r in ct.EXTERNAL])
    gained, lost, hit = (external(k) for k in ("gained", "lost", "hit"))
    before = (hit & ~gained) | lost
    if not np.array_equal(hit.sum(0)-before.sum(0), gained.sum(0)-lost.sum(0)):
        raise ValueError("Inconsistent changes for external readers")
    comparable = source["damaged"] & now["ext2_damaged"]
    repaired = source["repaired"] & now["ext2_repaired"]
    shared = source["strict"] & now["ext2_strict"]
    if np.any((shared & ~repaired) | (repaired & ~comparable)):
        raise ValueError("Invalid simultaneous repair")
    safe = shared & ~lost.any(0)
    clean_loss = np.logical_or.reduce([clean[r]["lost"] for r in ("res", *ct.EXTERNAL)])
    first = np.column_stack([source["hit"], hit.mean(0)])
    control = np.column_stack([reference, before.mean(0)])
    intervals = ct.paired(100*first, 100*control, weights, ("image_vs_ref", "external_vs_input"))
    return dict(n=len(reference), reference=pt.yes(reference), res_hit=pt.yes(source["hit"]),
                image_only=pt.yes(source["hit"] & ~reference), reference_only=pt.yes(reference & ~source["hit"]),
                ext_exposures=hit.size, ext_before=pt.yes(before), ext_after=pt.yes(hit),
                ext_gained=pt.yes(gained), ext_lost=pt.yes(lost), joint_damaged=pt.yes(comparable),
                joint_repaired=pt.yes(repaired), joint_strict=pt.yes(shared),
                joint_without_new_error=pt.yes(safe), also_preserves_clean=pt.yes(safe & ~clean_loss),
                **{row["metric"]+"_"+key+"_pp": row[key] for row in intervals for key in ("delta", "low", "high")})


def summarize(split):
    manifest = pt.read(pt.DOC/"splits"/(split+".json"))
    ids = manifest["samples"]
    results, gates, events = [], [], {}
    shared, weights = {}, None
    paired = split in ("test", "detail", "single_test")
    for folder in sorted((pt.DOC/"measurements").glob(f"*/{split}/*")):
        tag, route = folder.parents[1].name, folder.name
        reader = ct.reader_for(route)
        data = pt.records(folder, ids)
        raw, base = data["raw"], data["plain"]
        for method, d in data.items():
            entry = dict(model=tag, route=route, reader=reader, method=method)
            if route != "clean":
                gates.append(dict(**entry, n=len(ids), **breakdown(d, raw, reader)))
                if method != "raw":
                    results.append(dict(**entry, origin="input", **geometry(raw["rmse"], d["rmse"], d["displacement"])))
            # The edit column measures distance to plain for all stored images, including direct controls.
            if method not in ("raw", "plain", "late") and not method.startswith("input_"):
                results.append(dict(**entry, origin="plain", **geometry(base["rmse"], d["rmse"], d["edit"])))
            if paired and route in ct.PRIMARY:
                stats = pt.measures(d, raw)
                events[tag, method, route] = (stats["res"], stats["ext2_damaged"], stats["ext2_strict"])
                if weights is None:
                    labels = raw["label"]
                    weights = ct.boot_counts(labels)
                np.testing.assert_array_equal(d["label"], labels)
                shared[tag, method, route] = (stats, d["ref"] == labels)
        print("verified image geometry", split, tag, route, flush=True)
    table = pt.DOC/"tables"/split
    pt.write(table/"geometry.csv", results)
    pt.write(table/"strict_gates.csv", gates)
    if events and paired:
        joint, common = [], []
        for tag, method in sorted({(m, k) for m, k, _ in events}):
            clean, p, a = [events[tag, method, rt] for rt in ct.PRIMARY]
            c, g, h = clean[0], p[0], a[0]
            kept = c["hit"] & ~c["gained"]
            damaged = g["damaged"] & h["damaged"]
            repaired = g["repaired"] & h["repaired"]
            strict = g["strict"] & h["strict"]
            for rt in ct.PRIMARY:
                stats, ref = shared[tag, method, rt]
                common.append(dict(model=tag, method=method, route=rt,
                                   **same_image(stats, shared[tag, method, "clean"][0], ref, weights)))
            joint.append(dict(model=tag, method=method, n=len(ids), clean_hit=pt.yes(c["hit"]),
                              clean_lost=pt.yes(c["lost"]), clean_kept=pt.yes(kept),
                              clean_gained=pt.yes(c["gained"]),
                              all_hit=pt.yes(c["hit"] & g["hit"] & h["hit"]),
                              both_damaged=pt.yes(damaged), both_repaired=pt.yes(repaired),
                              both_strict=pt.yes(strict), kept_and_repaired=pt.yes(repaired & kept),
                              kept_and_strict=pt.yes(strict & kept),
                              both_ext_damaged=pt.yes(p[1] & a[1]), both_ext_strict=pt.yes(p[2] & a[2])))
        pt.write(table/"joint.csv", joint)
        pt.write(table/"same_image.csv", common)


def fixed_input_audit():
    """Compare every stored reader-specific prediction against the frozen upstream panel."""
    import experiment as ex
    data = ex.panels.pack()
    ids = pt.read(pt.DOC/"splits/test.json")["samples"]
    if ids != data["ids"]:
        raise ValueError("Input order differs from upstream archive")
    rows, differences = [], []
    for reader, inputs in data["expected"].items():
        for rt, expected in inputs.items():
            src = pt.DOC/"measurements/prior_180_single/test"/rt
            record = pt.records(src, ids)["raw"]
            y = record["label"]
            np.testing.assert_array_equal(y, data["y"].numpy())
            recorded, current = expected.numpy(), record[reader]
            if ex.s.ct.fingerprint([data["views"][rt]]) != pt.read(src/"complete.json")["outputs"]["raw"]:
                raise ValueError("Different query inputs")
            changed = current != recorded
            rows.append(dict(reader=reader, route=rt, n=len(ids), recorded=pt.yes(recorded == y),
                             replay=pt.yes(current == y), differences=pt.yes(changed)))
            for i in np.flatnonzero(changed):
                differences.append(dict(reader=reader, route=rt, sample=ids[i], actual=int(current[i]),
                                        prior=int(recorded[i]), label=int(y[i])))
    previous = pt.csv_rows(ex.panels.DEST/"differences.csv")
    if [{k: str(v) for k, v in r.items()} for r in differences] != previous:
        raise ValueError("Differences changed relative to the earlier panel replay")
    pt.write(pt.DOC/"tables/input_replay.csv", rows)
    pt.write(pt.DOC/"tables/input_differences.csv", differences)
    print("verified upstream", len(rows), "fixed-input reader combinations", differences, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("splits", nargs="+", choices=("dev", "test", "detail", "single_dev", "single_test",
                                                "matched_single", "archive_single", "inputs"))
    for name in p.parse_args().splits:
        if name == "inputs":
            fixed_input_audit()
        else:
            summarize(name)
