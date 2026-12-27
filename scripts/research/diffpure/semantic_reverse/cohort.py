"""Pinned development cases and common measurements. No path to test examples."""
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"shared_restore"))
import study as s
import diagnostics as val
import reference_masks
from advpur.research.diffpure.shared_restore import structure, replacement

DOC = s.paths.ROOT / "docs/research/diffpure/semantic_reverse/results"
ROOT = s.paths.ROOT / "outputs/diffpure/diagnostics/semantic_reverse_20261227"
DEVICE = "cuda:0"
METRICS = ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")
SEEDS = (27001, 27002, 27003)


def init():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Select exactly one idle physical GPU")
    spec = s.setup(DEVICE)
    model, identity = s.model(spec, DEVICE)
    old, digest = val.previous(spec, DEVICE)
    nets = {"res": model.classifier, "other": old}
    return spec, model, nets, dict(model=identity, old=digest, gpu=torch.cuda.get_device_name(0),
                                   torch=str(torch.__version__), batch=s.BS, split="val", data=s.PARENT,
                                   validation=spec["splits"]["val"], masks=s.json_hash(reference_masks.tag(spec, "val")))


def archive(spec, identity):
    meta = val.metadata()
    samples, src = val.data.paired(spec, "val")
    ids, y = samples["ids"], samples["y"]
    field = val.data.noise(samples, "val", DEVICE)
    if (meta["old"] != identity["old"] or
            val.data.metadata("val") != val.data.config(spec, identity["model"], samples, src, "val", field)):
        raise ValueError("Unexpected validation data, reader or noise")
    rows = [val.batch(meta, j) for j in range(0, len(y), s.BS)]
    if ([k for group in rows for k in group["ids"]] != ids or len(ids) != 413 or
            not torch.equal(y, torch.cat([b["y"] for b in rows]))):
        raise ValueError("Check validation order")
    data = {}
    for rt, name in zip(val.ROUTES, ("raw", "raw_current", "raw_old"), strict=True):
        data[rt] = {k: torch.cat([b["routes"][rt][k] for b in rows]) for k in ("x", "ddim", "pair", "v", "u")}
        if not torch.equal(data[rt]["x"], samples[name]):
            raise ValueError("Mismatched paired images")
    identity.update(archive=s.json_hash(meta), samples=s.json_hash(ids), labels=s.json_hash(y.tolist()),
                    field=s.ct.fingerprint([field]), source=src)
    return ids, y, data, field, reference_masks.get(spec, "val", ids)


def measure(nets, rt, name, image, x, clean, masks, y, ids, **extra):
    metrics = structure.evaluate(image, clean, x, *masks)
    values = {k: metrics[k] for k in (*METRICS, "displacement")}
    for reader, net in nets.items():
        values[reader] = net(image).argmax(1)
    values.update(extra)
    if any(v.shape != y.shape for v in values.values()) or not torch.isfinite(torch.stack(list(values.values()))).all():
        raise ValueError("Invalid development measures")
    cols = {k: [round(f, 8) for f in v.tolist()] for k, v in values.items()}
    for i, sid in enumerate(ids):
        yield dict(sample=sid, label=int(y[i]), route=rt, method=name, **{k: v[i] for k, v in cols.items()})


def publish(rows, protocol, dest, n=413):
    groups = {}
    for row in rows:
        groups.setdefault((row["route"], row["method"]), []).append(row)
    result = []
    order = [(r["sample"], r["label"]) for r in next(iter(groups.values()))]
    if len(set(order)) != len(order) or len(order) != n:
        raise ValueError("Wrong number of development samples")
    for (rt, method), vals in groups.items():
        if order != [(r["sample"], r["label"]) for r in vals]:
            raise ValueError("Unpaired development samples")
        count = {k: sum(r[k] == r["label"] for r in vals) for k in ("res", "other")}
        means = {k: round(sum(r[k] for r in vals)/n, 8) for k in (*METRICS, "displacement")}
        result.append(dict(route=rt, method=method, n=n, **count, **means))
        print(rt, method, count, *(round(means[k], 5) for k in METRICS), flush=True)
    s.paths.write_once(dest/"protocol.json", protocol)
    s.write_rows(dest/"scores.csv", result)
    s.write_rows(dest/"items.csv", rows)
    print("peak reserved MiB", s.gpu_memory(DEVICE), flush=True)
