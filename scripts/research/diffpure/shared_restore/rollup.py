"""One CPU pass over a locked image/reader panel. Verify the lineage before reporting any contrasts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import cross_reader as cross
import denominators
import freeze
import joint_evidence
import tables


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_group(plan, group, expected):
    def records(kind):
        folder = tables.DOC/kind/group
        meta, done = [freeze.read(folder/key) for key in ("protocol.json", "complete.json")]
        if done["protocol"] != digest(meta):
            raise ValueError(f"{group} has an invalid {kind} protocol")
        return meta, done

    image, stored = records("images")
    score, done = records("benchmark")
    n = 2425
    routes = list(cross.ROUTES[:5] if group == "controls" else cross.ROUTES)
    methods = image["methods"]
    if (image["group"] != group or image["routes"] != routes or image["n"] != n or image["batch"] != 10
            or image["panel"] != plan["panel"] or score["panel"] != plan["panel"]
            or image["ids"] != expected["ids"] or score["inputs"] != digest(image)
            or score["archive"] != stored["files"] or score["readers"] != list(cross.NAMES)
            or score["batch"] != 10 or done["methods"] != methods or done["n"] != n
            or done["routes"] != routes or set(done["hashes"]) != set(routes)
            or stored["n"] != len(routes)*len(methods)*n):
        raise ValueError(f"Unpaired measurements for {group}")
    if group in expected["models"]:
        entry = expected["models"][group]
        if (image["model"]["entry"] != entry or entry["parameters"] != image["model"]["network"]["parameters"]
                or list(entry["methods"]) != methods):
            raise ValueError(f"The deployed model differs from its plan for {group}")
    if group == "foundation" and sum(done["replayed"].values()) != 3*5*n:
        raise ValueError("Original predictions were not reproduced")
    return dict(group=group, n=n, routes=len(routes), methods=len(methods), outputs=stored["n"],
                protocol=digest(image), score=digest(score), tables=digest(done["hashes"]))


def validate(plan):
    panel = freeze.read(tables.DOC/"panel/protocol.json")
    primary = freeze.read(freeze.ROOT/"primary.json")
    if (digest(panel) != plan["panel"] or panel["routes"] != list(cross.ROUTES)
            or primary != freeze.primary(primary["source"])):
        raise ValueError("The fixed input panel or registered selection changed")
    if plan["tag"] == "primary":
        if plan != primary:
            raise ValueError("Use the registered primary plan")
    elif plan.get("primary", plan.get("plan")) != digest(primary):
        raise ValueError("The supplemental plan is not linked to the primary selection")
    models = {e["group"]: e for e in primary["models"]+plan.get("models", [])}
    expected = dict(ids=panel["ids"], models=models)
    if len(set(plan["groups"])) != len(plan["groups"]):
        raise ValueError("Duplicate group")
    return [validate_group(plan, k, expected) for k in plan["groups"]]


def aligned(plan, ids, values):
    panel = freeze.read(tables.DOC/"panel/protocol.json")
    if (digest([sid for sid, _ in ids]) != panel["ids"] or digest([y for _, y in ids]) != panel["labels"]
            or any((rt, "raw") not in values for rt in cross.ROUTES)):
        raise ValueError("Source IDs, labels or reference methods changed")
    for (rt, method), rows in values.items():
        if method == "raw" and (np.any(rows["displacement"]) or np.any(rows["linf"])):
            raise ValueError(f"Input is modified on {rt}")
        if (method not in ("pair", "ddim", "short", "direct", "short_shuffle", "low8")
                and np.max(rows["linf"]) > 8.001):
            raise ValueError(f"Unbounded edited image at {rt}/{method}")
        for k in cross.NAMES:
            if not np.all((rows[k+"_cos"] >= -1.0001) & (rows[k+"_cos"] <= 1.0001)):
                raise ValueError("Invalid feature comparison")
    return len(ids)*len(values)


def main(plan):
    start = time.monotonic()
    report = validate(plan)
    dest = cross.DEST/plan["tag"]
    ids, values = cross.resolve(plan["groups"])
    n = aligned(plan, ids, values)
    if n != sum(v["outputs"] for v in report):
        raise ValueError("Lost method or overlapping views")
    print("verified images", n, "readers", len(cross.NAMES), "seconds", round(time.monotonic()-start, 2), flush=True)
    tables.write(dest/"audit.csv", report)
    cross.summarize(ids, values, plan["comparisons"], dest)
    denominators.summarize(ids, values, dest)
    joint_evidence.summarize(ids, values, plan)
    hashes = {name: hashlib.sha256((dest/(name+".csv")).read_bytes()).hexdigest() for name in (
        "audit", "fidelity", "scores", "simultaneous", "alignment", "by_grid", "overview", "paired",
        "clean_paired", "input_counts", "same_repair", "own_repair", "own_counts", "repair_paired")}
    freeze.exact(dest/"verified.json", dict(plan=digest(plan), n=len(ids), images=n,
                 readings=n*len(cross.NAMES), resamples=5000, seed=tables.SEED, hashes=hashes))
    print("completed", plan["tag"], round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    main(freeze.read(tables.DOC.parents[4]/p.parse_args().plan))
