"""Decompose the cached test images without re-running, choosing, or fitting a model."""
import csv

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash
from ..spatial import audit
from . import evaluate as ev, moments as mo, protocol as p, report

METHODS = ("raw", *ev.METHODS)


def tile_summary(x, target, reference, window):
    """An exact symmetric decomposition of the within-window component of the MSE difference.

    A flat target window is assigned zero correlation and also counted separately.
    """
    u, v, b = [mo.tiles(image, window).double()*255 for image in (x, target, reference)]
    u, v, b = [values-values.mean(1, keepdim=True) for values in (u, v, b)]
    sx, sy, sb = [(t*t).mean(1).sqrt() for t in (u, v, b)]
    cov_y, cov_b = (u*v).mean(1), (u*b).mean(1)
    ry, rb = cov_y/(sx*sy).clamp_min(1.e-12), cov_b/(sx*sb).clamp_min(1.e-12)
    amplitude = sx*(sy-sb)*(2-ry-rb)
    correlation = -sx*(sy+sb)*(ry-rb)
    delta = 2*(sx*(sy-sb)-cov_y+cov_b)
    torch.testing.assert_close(delta, amplitude+correlation, atol=1.e-9, rtol=1.e-7)
    return dict(correlation=ry, invalid_correlation=((sx*sy) == 0).double(), sd=sy,
                amplitude_part=amplitude, correlation_part=correlation, alignment_change=delta)


def response(x, y, clean, out, window):
    """Compare the change in output with two orthogonal components of the disturbance."""
    attack, difference = [mo.tiles(v, window).double()*255 for v in (y-x, out-clean)]
    am, dm = (v.mean(1, keepdim=True) for v in (attack, difference))
    ac, dc = attack-am, difference-dm
    unit = lambda v: v.square().mean(1)
    torch.testing.assert_close(unit(attack), unit(am)+unit(ac))
    torch.testing.assert_close(unit(difference), unit(dm)+unit(dc))
    return dict(input_mean=unit(am), input_detail=unit(ac), output_mean=unit(dm), output_detail=unit(dc),
                mean_dot=(am*dm).mean(1), detail_dot=(ac*dc).mean(1))


def event_stats(y, base, out, src):
    def hit(sc):
        return (sc[src] == y).double()
    before, after = hit(base), hit(out)
    better = (out["ssim"] > base["ssim"]) & (out["rmse"] < base["rmse"])
    four = better & (out["edge_cos"] > base["edge_cos"]) & (out["bright_iou"] > base["bright_iou"])
    return dict(hit=after, fixed=(1-before)*after, lost=before*(1-after),
                delta_acc=after-before, delta_ssim=out["ssim"]-base["ssim"],
                delta_rmse=out["rmse"]-base["rmse"], better_pair=better.double(),
                better_four=four.double(), still_correct_and_better=before*after*four,
                correct_and_better=after*four)


def aggregate(v):
    d = {k: float(values.mean()) for k, values in v.items()}
    # Total dot product / total energy, not the mean of unstable per-image ratios.
    d["mean_slope"] = d["mean_dot"]/max(d["input_mean"], 1.e-12)
    d["detail_slope"] = d["detail_dot"]/max(d["input_detail"], 1.e-12)
    d["mean_energy_share"] = d["input_mean"]/max(d["input_mean"]+d["input_detail"], 1.e-12)
    return d


def chips(parts):
    return {key: values.flatten(1).mean(1).numpy() for key, values in parts.items()}


def combine(entries):
    return {key: np.mean([row[key] for row in entries], axis=0, dtype=np.float64) for key in entries[0]}


def compare(cfg, methods=METHODS, *, window=8):
    """Frozen at the first registered field and 120. Each source shares the same chip IDs."""
    seed = cfg["local_preconditioning"]["test_seed"]
    out = p.RESULTS/"mechanism"
    protocol = p.read_json(p.RESULTS/"test/protocol.json")
    ref = protocol["common"]
    labels = torch.as_tensor(ref["labels"])
    serials = list(csv.DictReader((p.RESULTS/"test/serials.csv").read_text(encoding="utf8").splitlines()))
    names = [r["label"] for r in serials]
    if any(int(r["sample_serials"]) != 1 for r in serials) or len(names) != 10:
        raise ValueError("This sensitivity analysis expects one vehicle per class")

    def read(method, group):
        meta, cached = ev.read(cfg, "test", method, 120, seed, group)
        report.check_alignment(ref, meta)
        if meta["weights"] != protocol["runs"][method+"_120"]["weights"]:
            raise ValueError("Model changed")
        return cached

    x = read("raw", "clean")["output"]
    raw = {g: read("raw", g) for g in ref["groups"] if g != "clean"}
    base = {g: read("direct", g) for g in raw}
    groups, by_chip, by_serial, intervals = [], [], [], []
    draws = audit.indices(len(labels))
    for method in methods:
        clean = read(method, "clean")["output"]
        scores = {}
        for group in raw:
            src = group.split("/")[0]
            rec = read(method, group)
            image = rec["output"]
            rows = chips(tile_summary(x, image, base[group]["output"], window))
            rows.update(chips(response(x, raw[group]["output"], clean, image, window)))
            rows.update({k: v.numpy() for k, v in event_stats(labels, base[group]["scores"], rec["scores"], src).items()})
            np.testing.assert_allclose(rows["output_mean"]+rows["output_detail"], rec["scores"]["residual"].numpy(),
                                       atol=1.e-4, rtol=1.e-5)
            scores[group] = rows
        for key in ("all", *ev.SOURCES, *ev.ATTACKS, *scores):
            items = [v for g, v in scores.items() if key in ("all", g, *g.split("/"))]
            pooled = combine(items)
            groups.append(dict(model=method, group=key, n=len(x), routes=len(items), **aggregate(pooled)))
        pooled = combine(list(scores.values()))
        for j, label in enumerate(labels.tolist()):
            by_chip.append(dict(model=method, index=j, label=label, **{k: float(v[j]) for k, v in pooled.items()}))
        for j, label in enumerate(names):
            mask = labels.numpy() == j
            diff = pooled["delta_acc"]
            by_serial.append(dict(model=method, label=label, n=int(mask.sum()), omit_acc=float(diff[~mask].mean()),
                                  omit_ssim=float(pooled["delta_ssim"][~mask].mean()),
                                  **aggregate({k: v[mask] for k, v in pooled.items()})))
        for key in ("delta_acc", "delta_ssim", "delta_rmse", "amplitude_part", "correlation_part",
                    "alignment_change", "lost", "fixed", "better_four", "correct_and_better"):
            intervals.append(dict(model=method, metric=key, **audit.interval(pooled[key], draws)))
    p.save_csv(out/"routes.csv", groups)
    p.save_csv(out/"chips.csv", by_chip)
    p.save_csv(out/"vehicles.csv", by_serial)
    p.save_csv(out/"intervals.csv", intervals)
    atomic_json(out/"protocol.json", dict(window=window, code=file_hash(__file__), test=protocol["details"],
                methods=list(methods), n=len(x), seed=seed, baseline="direct", groups=len(raw),
                slope="total projected dot product divided by total input perturbation energy in that component",
                interpretation="paired post-hoc diagnostics; one vehicle serial per class"))
    for row in groups:
        if row["group"] == "all":
            print(row["model"], *(f"{k}={row[k]:.4f}" for k in (
                "hit", "correlation", "amplitude_part", "correlation_part", "mean_slope", "detail_slope")))


def archive_controls(cfg):
    from . import controls
    baseline = p.read_json(p.REPORT)["stages"][p.BASELINE]
    data = p.development(cfg)
    archive, rows = {}, []
    for key in controls.BASELINES:
        path = p.folder(cfg)/key
        record = p.read_json(path/"training.json")
        if (record["stamp"] != baseline["initial"] or record["sha256"] != file_hash(path/"ema.pt")
                or record["spec"] != controls.spec(cfg, data, key) or record["trace"][-1]["step"] != baseline["step"]
                or record["ema"] != p.read_json(p.RESULTS/"gradients"/(key+".json"))["weights"]):
            raise ValueError("Unexpected training protocol or gradient probe")
        archive[key] = {k: v for k, v in record.items() if k != "trace"}
        rows.extend(dict(method=key, **r) for r in record["trace"])
        print(key, len(record["trace"]), record["trace"][-1])
    atomic_json(p.RESULTS/"controls.json", archive)
    p.save_csv(p.RESULTS/"controls.csv", rows)
