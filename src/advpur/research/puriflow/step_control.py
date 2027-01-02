"""MSTAR step-size diagnostic after the main five-step reproduction. Test inputs remain fixed."""
from __future__ import annotations

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from ...common.artifacts import atomic_json
from ...common.evaluation.arithmetic import evaluation_arithmetic
from ..aaopt_puriflow import experiment as e, protocol as p, report


@torch.no_grad()
def run(device):
    ds = "mstar"
    study = p.r.load(ds, device)
    doc = p.DOC / ds
    cohort = p.record(study)
    p.base.bind(doc / "cohort.json", cohort)
    pipe = p.Pipeline(ds, device)
    output = p.root(ds) / "step_control"
    names = ("input", "iosd", "puriflow_iosd")
    grids = {}
    observations = []
    audit = {}
    for key in names:
        rows = [report.payload(ds, cohort, key, route)[0] for route in p.ROUTES]
        fields = (*report.QUALITY, "bright_iou")
        grids[key] = {k:torch.stack([row[k] for row in rows]).numpy() for k in ("pred", *fields)}
        grids[key]["hit"] = grids[key]["pred"] == study.labels.numpy()
    for name in names[1:]:
        provenance = pipe.build(name)
        original = pipe.nets[name].spec
        if original["lr"] != .1 or original["steps"] != 5 or original["t_min"] != .4 or original["t_max"] != .6:
            raise ValueError("Unexpected original five-step protocol")
        pipe.nets[name].spec = dict(original, lr=.01)
        provenance["scoreopt"] = pipe.nets[name].spec
        key = name+"_small_lr"
        rows, audit[key] = [], {}
        for j, route in enumerate(p.ROUTES):
            path = output / key / (route+".pt")
            stamp = dict(e.binding(cohort, name, route, provenance), control=p.r.rgb.code(__file__))
            if path.with_suffix(".json").exists():
                result = e.cache.cached(path, stamp)
                info = p.r.sar.read_json(path.with_suffix(".json"))["audit"]
            else:
                result, info = e.apply(study, pipe, name, route, len(study.ids), p.settings()["seed"])
                digest = p.r.sar.save_tensor(path, result)
                atomic_json(path.with_suffix(".json"), dict(identity=stamp, sha256=digest, audit=info))
            rows.append(result)
            audit[key][route] = info
            for i, uid in enumerate(study.ids):
                observations.append(dict(method=key, route=report.ROUTE_KEY[j], id=uid, label=int(study.labels[i]),
                                         pred=int(result["pred"][i]), **{k:float(result[k][i]) for k in fields}))
        grids[key] = {k:torch.stack([row[k] for row in rows]).numpy() for k in ("pred", *fields)}
        grids[key]["hit"] = grids[key]["pred"] == study.labels.numpy()
    labels = study.labels.tolist()
    summary = report.summary(grids, labels, fields)
    counts = report.bootstrap(labels, **p.settings()["bootstrap"])
    comp = []
    for a, b in (("iosd_small_lr", "iosd"), ("puriflow_iosd_small_lr", "puriflow_iosd"),
                 ("puriflow_iosd_small_lr", "iosd_small_lr")):
        for route, sl in zip(report.ROUTE_KEY, report.slices(), strict=True):
            comp.append(dict(method=a, reference=b, route=route,
                             **report.paired(counts, grids[a]["hit"][sl], grids[b]["hit"][sl])))
    report.store(doc / "step_control.csv", summary)
    report.store(doc / "step_paired.csv", comp)
    report.store(doc / "step_images.csv.gz", observations)
    atomic_json(doc / "step_meta.json", dict(post_hoc=True, n=len(study.ids), lr=.01, audit=audit,
                                            weights=provenance, batch=p.settings()["batch_opt"]))
    for row in summary:
        if row["route"] in ("attacks", "clean"):
            print(row["method"], row["route"], row["accuracy"], row["ssim"], flush=True)


if __name__ == "__main__":
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(p.r.rgb.only_device())
