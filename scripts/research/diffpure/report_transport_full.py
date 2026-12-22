"""Audit frozen cohort identities and summarize paired differences in percentage points."""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from collect_transport_full import DEFAULT, ROOT, file_hash, json_hash, read, resolve_path

DOCS = ROOT / "docs/research/diffpure/clean_response_transport/results_20261222"


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_protocol(out, dest, spec):
    transfer = read(out / "transfer/protocol.json")
    vp = read(out / "vp/protocol.json")
    if transfer["ids"] != vp["ids"]:
        raise ValueError("VP and DDIM extension cohorts differ")
    cfg = spec["config"]
    protocol = dict(
        scope="MSTAR SOC clean transport diagnostic", source_protocol=spec["source"],
        collected=read(out / "collected.json"), gpu=spec["gpu"], torch=spec["torch"],
        dataset=cfg["dataset"]["version"], splits=spec["splits"], classes=spec["classifier"]["classes"],
        manifest=cfg["resources"]["manifest_sha256"], diffusion=cfg["diffusion"],
        ema_sha256=spec["model"]["sha256"], classifier_sha256=spec["classifier"]["sha256"],
        training_hashes=read(out / "models/training.json"), plans=spec["plans"], batch=spec["batch"],
        levels=spec["levels"], ddim=cfg["purification"], vp=vp["sampling"],
        attacks=cfg["attacks"], transfer_inputs={
            key: {name: val for name, val in cache.items() if name != "path"}
            for key, cache in transfer["cache"].items()
        },
        extension={k: transfer[k] for k in ("ids", "seed", "noise", "probe", "brownian_start")},
        train_ids=spec["ids"]["train"], val_ids=spec["ids"]["val"],
        test_ids="predictions.csv in recorded order, first 200 are pilot",
        scores={k: read(out / f"{k}.json") for k in ("test", "repeat", "transfer", "vp", "mobile")},
        bootstrap=dict(unit="image", repeats=2000, seed=20261222, quantiles=[.025, .975]),
        eot={p.parent.name: dict(protocol=read(p.parent / "protocol.json"), time=read(p))
             for p in sorted(out.glob("eot*/complete.json"))},
    )
    if protocol["collected"]["protocol"] != json_hash(spec):
        raise ValueError("Wrong collection")
    for name in ("complete", "gradient"):
        path = out / "guided" / f"{name}.json"
        if path.exists():
            protocol["guided_" + name] = read(path)
    (dest / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")


def interval(delta):
    rng = np.random.default_rng(20261222)
    resamples = [delta[rng.integers(0, len(delta), (100, len(delta)))].mean(1) for _ in range(20)]
    return np.round(np.quantile(np.concatenate(resamples)*100, [.025, .975]), 4)


def contrast(stage, route, method, ref, hit, base):
    delta = hit.astype(int) - base.astype(int)
    low, high = interval(delta)
    return dict(stage=stage, route=route, method=method, ref=ref, n=len(delta),
                correct=int(hit.sum()), accuracy=round(hit.mean()*100, 4),
                saved=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                delta_pp=round(delta.mean()*100, 4), low=low, high=high)


def table(out, stage):
    path = out / f"{stage}.csv"
    if file_hash(path) != read(path.with_suffix(".json"))["sha256"]:
        raise ValueError("Changed results")
    by_method = defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            group = by_method[row["route"], row["method"]]
            if row["sample"] in group or row["stage"] != stage:
                raise ValueError("Duplicate sample or stage mismatch")
            if int(row["correct"]) != (int(row["label"]) == int(row["prediction"])):
                raise ValueError("Invalid correctness flag")
            if not all(np.isfinite(float(row[k])) for k in ("edit", "error", "residual_score")):
                raise ValueError("Non-finite measurement")
            group[row["sample"]] = row
    return by_method


def summarize(data, stage, ids, routes, spec):
    rows = []
    methods = sorted(m for r, m in data if r == "clean")
    if len(methods) != 20:
        raise ValueError(methods)
    scores = {}
    for route in routes:
        for method in methods:
            records = [data[route, method][sid] for sid in ids]
            if any(int(r["label"]) != spec["classifier"]["classes"].index(r["sample"].split("/")[1])
                   for r in records):
                raise ValueError("Label mismatch")
            scores[route, method] = np.array([int(r["correct"]) for r in records])
    groups = {"joint": routes}
    if len(routes) > 3:
        groups = {k+"_joint": ["clean", k+"_pgd", k+"_autoattack"]
                  for k in ("res8", "res4", "mob8")}
    for key, members in groups.items():
        for method in methods:
            scores[key, method] = np.logical_and.reduce([scores[r, method] for r in members])
    for route in [*routes, *groups]:
        for method in methods:
            rec = contrast(stage, route, method, "ddim", scores[route, method], scores[route, "ddim"])
            if stage == "vp":
                rec["ref"] = "vp"
                if method == "ddim":
                    rec["method"] = "vp"
            for name in ("edit", "error"):
                rec[name] = (round(float(np.mean([float(data[route, method][sid][name])
                                                   for sid in ids])), 5) if route in routes else "")
            rows.append(rec)
        for ref in ("input", "single", "residual"):
            rec = contrast(stage, route, "full", ref, scores[route, "full"], scores[route, ref])
            rows.append(dict(rec, edit="", error=""))
    return rows


def eot_results(out, folder):
    spec = read(folder / "protocol.json")
    metadata = read(out / "protocol.json")
    if spec["models"] != read(out / "models/training.json") or spec["source"] != json_hash(metadata):
        raise ValueError("Inconsistent EOT protocol")
    if spec["ids"] != read(out / "transfer/protocol.json")["ids"][:len(spec["ids"])]:
        raise ValueError("Wrong EOT cohort")
    scores = defaultdict(list)
    audit = []
    for kind in ("ddim", "full", "residual"):
        ids = []
        for path in sorted(folder.glob(kind + "_*.json")):
            record = read(path)
            ids.extend(record["ids"])
            if not 0 <= record["linf"] <= spec["config"]["epsilon"]+2e-6:
                raise ValueError("Invalid perturbation")
            for i, sid in enumerate(record["ids"]):
                if metadata["classifier"]["classes"][record["labels"][i]] != sid.split("/")[1]:
                    raise ValueError("Wrong EOT label")
                if not 0 < record["grad"][i] < float("inf"):
                    raise ValueError("Invalid input gradient")
                audit.append(dict(run=folder.name, sample=sid, method=kind, label=record["labels"][i],
                                  clean=record["predictions"]["clean"][i],
                                  adaptive=record["predictions"]["adaptive"][i],
                                  gradient_l2=record["grad"][i]))
                for route in ("clean", "adaptive"):
                    scores[route, kind].append(record["predictions"][route][i] == record["labels"][i])
        if ids != spec["ids"]:
            raise ValueError("EOT coverage")
    rows = []
    for (route, kind), values in scores.items():
        rec = contrast(folder.name, route, kind, "ddim", np.array(values), np.array(scores[route, "ddim"]))
        rows.append(dict(rec, edit="", error=""))
    return rows, audit


def main(out, dest):
    spec = read(out / "protocol.json")
    ids = spec["ids"]["test"]
    if len(ids) != 2425 or len(set(ids)) != 2425:
        raise ValueError("Full split expected")
    results, audits, examples = [], [], []
    dest.mkdir(parents=True, exist_ok=True)
    for stage in ("test", "repeat", "transfer", "mobile", "vp"):
        data = table(out, stage)
        if stage == "test":
            cohorts = {"all": ids, "pilot": ids[:200], "remaining": ids[200:]}
        elif stage == "repeat":
            cohorts = {stage: ids[:200]}
        else:
            source = read(out / ("transfer" if stage == "mobile" else stage) / "protocol.json")
            if source["source"] != json_hash(spec) or json_hash(source) != read(out / f"{stage}.json")["protocol"]:
                raise ValueError("Changed protocol")
            extra = source["ids"]
            if len(set(extra)) != 200 or not set(extra).issubset(ids[200:]):
                raise ValueError("Invalid extension sample")
            cohorts = {stage: extra}
        routes = sorted(set(r for r, _ in data))
        if len(routes) != (7 if stage in ("transfer", "mobile") else 3):
            raise ValueError("Missing evaluation route")
        if any(set(group) != set(next(iter(cohorts.values()))) for group in data.values()):
            raise ValueError("Unexpected cohort")
        for label, subset in cohorts.items():
            results.extend(summarize(data, label, subset, routes, spec))
        if stage == "test":
            for sid in ids:
                row = dict(sample=sid, pilot=int(sid in ids[:200]), label=data["clean","raw"][sid]["label"])
                for route in routes:
                    for method in ("raw", "ddim", "input", "single", "full", "residual", "p90",
                                   "full_6302", "full_6303"):
                        row[f"{route}_{method}"] = data[route,method][sid]["prediction"]
                examples.append(row)
    for complete in sorted(out.glob("eot*/complete.json")):
        rows, audit = eot_results(out, complete.parent)
        results.extend(rows)
        audits.extend(audit)
    write(dest / "summary.csv", results)
    write(dest / "predictions.csv", examples)
    if audits:
        write(dest / "adaptive.csv", audits)
    export_protocol(out, dest, spec)
    for r in results:
        if r["ref"] in ("ddim", "vp") and r["method"] in ("ddim", "vp", "full", "single", "residual"):
            print(r["stage"], r["route"], r["method"], r["accuracy"], r["delta_pp"], r["low"], r["high"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    args = parser.parse_args()
    main(resolve_path(args.output), resolve_path(args.dest))
