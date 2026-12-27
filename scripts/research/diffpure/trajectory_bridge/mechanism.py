"""Offline checks for the reference ablation, error decomposition and sign averaging."""
from __future__ import annotations

import argparse
import hashlib
import numpy as np

import contrasts as ct
import pair_tables as pt

OUT = pt.DOC/"tables/dev"
PROBE = ("prior_120", "bridge75_120", "roll75_120", "roll75_20", "roll75_40")
ROUTES = ("clean", "pgd", "old")


def decompose(clean, observed, gap):
    """E|P-x|² = E|Q-x|² + E|P-Q|² + 2 E[(P-Q)(Q-x)] in display units."""
    a, b, d = (np.asarray(z, dtype=float) for z in (clean, observed, gap))
    if not (a.shape == b.shape == d.shape and np.isfinite([a, b, d]).all()):
        raise ValueError("Invalid paired RMS")
    # The archived per-chip distances are from float32 calculations.
    if np.any(np.minimum(np.minimum(a, b), d) < 0) or np.any(np.abs(a-b) > d+5e-5) or np.any(d > a+b+5e-5):
        raise ValueError("RMS values violate the triangle inequality")
    return dict(observed=b*b, clean=a*a, response=d*d, interaction=b*b-a*a-d*d)


def estimates(weights, data):
    values = np.column_stack(list(data.values()))
    return ct.paired(values, np.zeros_like(values), weights, list(data))


def outline(ids, labels):
    """Concise index to the original E0 through E10 questions, using development data."""
    data = {(r["model"], r["method"], r["route"]): r for r in pt.csv_rows(OUT/"summary.csv")}
    refs = {(r["model"], r["method"], r["route"]): r for r in pt.csv_rows(OUT/"reference.csv")}
    rd = {(r["model"], r["method"], r["route"], r["reader"]): r for r in pt.csv_rows(OUT/"readers.csv")}
    jobs = [("E0", "prior_180_single", "reference"), ("E1", "prior_180_single", "plain"),
            ("E2", "prior_180_single", "fit"), ("E1", "prior_120", "plain"), ("E2", "prior_120", "fit")]
    for suffix in ("_sde", ""):
        jobs.extend([("E3", "old_b0_120"+suffix, "plain"), ("E4", "old_b0_120"+suffix, "fit")])
        for kind in ("d0", "d1"):
            jobs.extend([("E5-base", f"old_{kind}_120{suffix}", "plain"),
                         ("E5", f"old_{kind}_120{suffix}", "fit")])
    for code, group, new in (("E6", "clean", "E6-refit"), ("E7", "direct", "E10"), ("E8", "bridge", "E9"),
                             ("A4", "direct75", "A4-refit"), ("A5", "bridge75", "A5-refit"),
                             ("roll", "roll75", "roll-refit")):
        for t in ((120,) if not group.endswith("75") else (120, 40, 20)):
            for kind, key in (("plain", code+"-base"), ("b1", code+"-B1"), ("b2", code), ("fit", new)):
                jobs.append((key, f"{group}_{t}", kind))
    rows = []
    for code, tag, method in jobs:
        query = "plain" if method == "reference" else method
        meta = {rt: refs[tag, query, rt] for rt in ROUTES}
        record = dict(experiment=code, model=tag, method=method, n=len(ids))
        for rt in ROUTES:
            record["ref_"+rt] = meta[rt]["reference"]
            values = data[tag, query, rt]
            if int(values["n"]) != len(labels):
                raise ValueError("Method compared on a different partition")
            for net in ("res", "other"):
                record[net+"_"+rt] = (values[net] if method != "reference"
                                      else meta[rt]["reference"] if net == "res" else "")
            for k in ("rmse", "ssim", "five"):
                record[k+"_"+rt] = "" if method == "reference" else values[k]
            name, subject, metric = ("lost", "res", "flips") if rt == "clean" else ("strict", ct.reader_for(rt), "strict")
            record[metric+"_"+rt] = "" if method == "reference" else rd[tag, query, rt, subject][name]
        rows.append(record)
    pt.write(OUT/"proposal.csv", rows)


def trajectory(ids, labels):
    w = ct.boot_counts(labels)
    rows, intervals = [], []
    for level in (20, 40, 120):
        for route in ("pgd", "old"):
            series = {}
            for family in ("prior", "direct75", "bridge75", "roll75"):
                tag = f"{family}_{level}"
                source = pt.csv_rows(pt.DOC/"paths"/tag/(route+".csv.gz"))
                for step in (1, 5, 10, 15, 20):
                    items = [r for r in source if int(r["step"]) == step]
                    if [r["sample"] for r in items] != ids or [int(r["label"]) for r in items] != list(labels):
                        raise ValueError("Trajectory rows are not paired by original")
                    def col(key):
                        return np.array([float(r[key]) for r in items])
                    effects = decompose(col("clean_error"), col("x0_error"), col("x0_gap"))
                    stats = dict(**effects, clean_rmse=col("clean_error"), observed_rmse=col("x0_error"),
                                 output_gap=col("x0_gap"), projection=col("x0_projection"),
                                 relative_gap=col("relative_gap"))
                    series[family, step] = stats
                    rows.append(dict(model=tag, route=route, level=level, step=step, n=len(ids),
                                     **{k: pt.avg(v) for k, v in stats.items()}))
            for step in (1, 5, 10, 15, 20):
                for left, right in (("roll75", "bridge75"), ("direct75", "bridge75"), ("bridge75", "prior")):
                    diff = {k: v-series[right, step][k] for k, v in series[left, step].items()}
                    for item in estimates(w, diff):
                        intervals.append(dict(level=level, route=route, step=step, first=left,
                                              control=right, n=len(ids), **item))
    pt.write(OUT/"energy.csv", rows)
    pt.write(OUT/"energy_contrasts.csv", intervals)


def readouts(ids, labels):
    rows, intervals = [], []
    w = ct.boot_counts(labels)
    for route in ROUTES:
        folder = pt.DOC/"measurements"
        def records(tag):
            root = folder/tag/"dev"/route
            data = pt.records(root, ids)
            np.testing.assert_array_equal(data["raw"]["label"], labels)
            return data, pt.read(root/"protocol.json")
        original, fixed = records("prior_120")
        for group in ("clean", "direct", "bridge", "direct75", "bridge75", "roll75"):
            for t in ((120,) if not group.endswith("75") else (20, 40, 120)):
                tag = f"{group}_{t}"
                data, config = records(tag)
                if config["refs"]["b1"] != fixed["refs"]["v"]:
                    raise ValueError("Old reference was not fixed")
                np.testing.assert_array_equal(data["b1"]["ref"], original["plain"]["ref"])
                reader = ct.reader_for(route)
                for label, method in (("B1", "b1"), ("B2", "b2"), ("B3", "fit")):
                    item, plain = data[method], data["plain"]
                    votes = np.bincount(item["ref"].astype(int), minlength=10)
                    rows.append(dict(model=tag, route=route, variant=label, method=method, n=len(ids),
                                     reader=reader, base=pt.yes(plain[reader] == labels),
                                     hit=pt.yes(item[reader] == labels), res=pt.yes(item["res"] == labels),
                                     other=pt.yes(item["other"] == labels),
                                     ref_classes=pt.yes(votes), ref_top=int(votes.argmax()), ref_peak=int(votes.max()),
                                     rmse=pt.avg(item["rmse"]), ssim=pt.avg(item["ssim"]),
                                     **pt.complement(item, plain)))
                for a, b in (("fit", "b2"), ("b2", "b1"), ("fit", "b1")):
                    l, r = [ct.columns(data[m], data["raw"], reader) for m in (a, b)]
                    diff = {k: l[k]-r[k] for k in ("ref_hit_pp", "hit_pp", "strict_pp", "rmse", "ssim")}
                    for estimate in estimates(w, diff):
                        intervals.append(dict(model=tag, route=route, reader=reader, method=a, baseline=b,
                                              n=len(ids), **estimate))
    pt.write(OUT/"readout_ablation.csv", rows)
    pt.write(OUT/"readout_contrasts.csv", intervals)


def normalizers(ids, labels):
    """Local only. Compare the training moments stored in the frozen 1024-D inputs."""
    import torch
    import experiment as ex
    import readout
    spec = ex.s.setup("cpu")
    torch.set_num_threads(3)
    shared, identity = ex.s.model(spec, "cpu")
    old = shared.reader
    replay = pt.read(OUT/"target_replay.json")
    if (ex.s.ct.fingerprint([old.output_center, old.output_scale]) != replay["old_stats"]
            or identity["classifier"] != replay["teacher"]):
        raise ValueError("Incorrect original reader or clean teacher")
    rows = []
    for path in sorted((pt.DOC/"readers").glob("*/complete.json")):
        name = path.parent.name
        meta = pt.read(pt.DOC/"train"/name/"complete.json")
        cfg = pt.read(path.parent/"protocol.json")
        new = readout.get(shared, name, meta["sha256"])
        if (cfg["level"] != [100, 180] or new.mean.shape != (1024,) or cfg["data"]["ids"] != replay["originals"]
                or pt.read(path)["target"] != replay["current"]
                or ex.s.ct.fingerprint([new.output_center, new.output_scale]) != replay["current_stats"]):
            raise ValueError(f"{name} incompatible reader statistics")
        mean = ((new.mean-old.mean)/old.scale).double().numpy()
        ratio = (new.scale/old.scale).double().numpy()
        valid = (old.scale > 1e-5).numpy() & (new.scale > 1e-5).numpy()
        if not np.isfinite(mean).all() or not np.isfinite(ratio).all():
            raise ValueError("Nonfinite training moments")
        rows.append(dict(model=name, samples=cfg["data"]["n"], dim=len(mean), nonfloor=pt.yes(valid),
                         shift_over_one=pt.yes(np.abs(mean) > 1), shifted_nonfloor=pt.yes(valid & (np.abs(mean) > 1)),
                         shift_median=round(float(np.median(np.abs(mean[valid]))), 7),
                         shift_p90=round(float(np.quantile(np.abs(mean[valid]), .9)), 7),
                         scale_median=round(float(np.median(ratio[valid])), 7),
                         scale_p90=round(float(np.quantile(ratio[valid], .9)), 7),
                         prior=identity["mlp"], refit=pt.read(path)["reader"]))
    if len(rows) != 12:
        raise ValueError("Incomplete observation comparison")
    pt.write(OUT/"training_shift.csv", rows)


def sign_alignment(plus, minus, mean):
    """Cosine between two tensors, from two RMS norms and the RMS of their average."""
    a, b, m = [np.asarray(v, dtype=float) for v in (plus, minus, mean)]
    decompose(a, b, 2*m)
    if np.any(a*b <= 1e-12):
        raise ValueError("Sign cosine undefined for an empty response")
    cos = (4*m*m-a*a-b*b)/(2*a*b)
    if not np.all(np.abs(cos) <= 1.00001):
        raise ValueError("Branch values not from the same arithmetic average")
    return np.clip(cos, -1, 1)


def branches(ids, labels):
    rows, intervals = [], []
    w = ct.boot_counts(labels)
    for tag in PROBE:
        for route in ROUTES:
            root = pt.DOC/"branches"/tag/route
            info = pt.read(root/"protocol.json")
            meta = pt.DOC/"generated"/tag/"dev"/route/"plain.json"
            content = meta.read_bytes().replace(b"\r\n", b"\n")
            digests = {hashlib.sha256(z).hexdigest() for z in (content, content.replace(b"\n", b"\r\n"))}
            if (info["cpu_reconstructed_negative"] or info["max_mean_error"] != 0 or info["max_tolerance"] != 0
                    or info["data"] != pt.sha(root/"items.csv.gz") or info["inputs"] not in digests
                    or info["model"] != tag or info["route"] != route or info["n"] != len(ids)
                    or info["weights"] != pt.read(meta)["weights"] or info["scales"] != [0, .25, .5, .75, 1]):
                raise ValueError("Inconsistent branch record")
            all_rows = pt.csv_rows(root/"items.csv.gz")
            if len(all_rows) != len(ids)*10:
                raise ValueError("Missing or repeated sign")
            splits = {}
            for scale in info["scales"]:
                for sign in ("plus", "minus"):
                    block = [r for r in all_rows if float(r["weight"]) == scale and r["sign"] == sign]
                    if [r["sample"] for r in block] != ids or [int(r["label"]) for r in block] != list(labels):
                        raise ValueError("Samples not matched for sign averaging")
                    splits[scale, sign] = {k: np.array([float(r[k]) for r in block])
                                           for k in block[0] if k not in ("sample", "sign", "weight", "label")}
            p, q, m = splits[1, "plus"], splits[1, "minus"], splits[0, "plus"]
            controls = pt.records(pt.DOC/"measurements"/tag/"dev"/route, ids)["plain"]
            for key, value in m.items():
                np.testing.assert_array_equal(value, splits[0, "minus"][key])
                if key in ("res", "other", "mob"):
                    np.testing.assert_array_equal(value, controls[key])
                if key in ("rmse", "ssim"):
                    np.testing.assert_allclose(value, controls[key], rtol=0, atol=2e-5)
            stat = {}
            for col in ("rmse", "detail"):
                stat[col+"_cos"] = sign_alignment(p[col], q[col], m[col])
                power = .5*(p[col]**2+q[col]**2)
                stat[col+"_fraction"] = m[col]**2/power
                stat[col+"_opposed_pp"] = 100.*(stat[col+"_cos"] < 0)
            for net in ("res", "other", "mob"):
                both = (p[net] == labels) & (q[net] == labels)
                avg = (p[net+"_avg_logits"] == labels)
                ok = m[net] == labels
                np.testing.assert_array_equal(p[net+"_avg_logits"], q[net+"_avg_logits"])
                stat[net+"_score_over_image_pp"] = 100.*avg-100.*ok
                stat[net+"_both_right_mean_wrong_pp"] = 100.*(both & ~ok)
            for estimate in estimates(w, stat):
                intervals.append(dict(model=tag, route=route, n=len(ids), **estimate))
            for scale in info["scales"]:
                a, b = [splits[scale, sign] for sign in ("plus", "minus")]
                record = dict(model=tag, route=route, n=len(ids), weight=scale,
                              **{k: pt.avg((a[k]+b[k])*.5) for k in ("rmse", "detail", "clean_detail", "ssim")})
                for name in ("res", "other", "mob"):
                    for part, col in (("plus", a[name]), ("minus", b[name]), ("scores", a[name+"_avg_logits"])):
                        record[name+"_"+part] = pt.yes(col == labels)
                rows.append(record)
    pt.write(OUT/"signs.csv", rows)
    pt.write(OUT/"sign_contrasts.csv", intervals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    tasks = {"trajectory": trajectory, "readouts": readouts, "branches": branches, "normalizers": normalizers,
             "outline": outline}
    p.add_argument("tasks", choices=tuple(tasks), nargs="+")
    samples = pt.read(pt.DOC/"splits/dev.json")["samples"]
    target = pt.records(pt.DOC/"measurements/prior_120/dev/clean", samples)["raw"]["label"]
    for name in p.parse_args().tasks:
        tasks[name](samples, target)
        print("verified", name, "on", len(samples), "originals", flush=True)
