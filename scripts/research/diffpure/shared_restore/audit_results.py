"""Independent, standard-library check of archived five-reader counts. No model or image device required."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[4]
DOC = PROJECT/"docs/research/diffpure/shared_restore"
RESULTS = DOC/"results"
IMAGES = PROJECT/"outputs/diffpure/diagnostics/shared_restore_20261226/images"
READERS = ("res", "mob", "vit", "swin", "vgg")
N = 2425
ERROR = ("rmse", "stable_rmse", "dark_rmse", "contrast_rmse")
METRICS = ("ssim", *ERROR)
PANELS = ("primary", "repeat", "isolate", "trajectory", "spatial_decoder", "identity_check",
          "bounded_png", "translation", "amplitude")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evidence(y, clean, raw, z, readers):
    """The same reader must be eligible, regain correctness AND approach its own clean feature."""
    five = z["ssim"] > raw["ssim"] and all(z[k] < raw[k] for k in ERROR)
    changed = raw["rmse"] > 0
    damaged = {r for r in readers if changed and clean[r] == y and raw[r] != y}
    right = {r for r in readers if z[r] == y}
    closer = {r for r in readers if z[r+"_cos"] > raw[r+"_cos"]}
    return five, damaged, right, closer


def track(counters, route, method, y, clean, raw, z):
    for reader in READERS:
        counters["correct"][route, method, reader] += int(z[reader] == y)
    if route == "clean":
        return
    reader, attack = route.split("8_")
    if reader == "res":
        five, damaged, right, closer = evidence(y, clean, raw, z, READERS[1:])
        for label, group in (("external4", set(READERS[1:])), ("fresh3", set(READERS[2:]))):
            counts = counters["same"][attack, method, label]
            counts["five"] += int(five)
            counts["two_damage"] += int(len(damaged & group) >= 2)
            counts["right_and_closer"] += int(five and len(right & closer & group) >= 3)
            counts["repaired_twice"] += int(five and len(right & closer & damaged & group) >= 2)
    else:
        five, damaged, right, closer = evidence(y, clean, raw, z, (reader,))
        counts = counters["own"][attack, method, reader]
        counts["damaged"] += int(bool(damaged))
        counts["correct"] += int(bool(right))
        counts["five"] += int(five)
        counts["repaired"] += int(bool(right & damaged))
        counts["repaired_five_closer"] += int(five and bool(right & closer & damaged))


def check_panel(tag, groups, panel):
    root = RESULTS/"cross_reader"/tag
    plan, done = read(DOC/(tag+".json")), read(root/"verified.json")
    require(done["plan"] == digest(plan) and plan["tag"] == tag and plan["panel"] == digest(panel), tag)
    require(done["n"] == N and len(done["hashes"]) == 14, tag+" summary")
    for k, checksum in done["hashes"].items():
        require(sha(root/(k+".csv")) == checksum, f"{tag} changed summary {k}")
    audit = list(rows(root/"audit.csv"))
    require([a["group"] for a in audit] == plan["groups"] and len(set(plan["groups"])) == len(audit)
            and all(int(r["n"]) == N for r in audit), tag+" groups")
    total = sum(int(r["outputs"]) for r in audit)
    require(total == done["images"] and total*len(READERS) == done["readings"], tag+" totals")
    for r in audit:
        current = r["group"]
        require(groups.setdefault(current, r) == r, "Repeated controls differ "+current)
    return dict(tag=tag, groups=len(audit), outputs=total, tables=len(done["hashes"]), verified=digest(done))


def verify_files(group, meta, record):
    base = IMAGES/group
    h = hashlib.sha256()
    count = size = 0
    for route in meta["routes"]:
        for j in range(0, N, meta["batch"]):
            file = base/route/f"{j:04d}.pt"
            side = read(file.with_suffix(".json"))
            require(side["identity"] == [record["protocol"], route, j], f"Image index {file}")
            value = sha(file)
            require(value == side["sha256"], f"Image data {file}")
            h.update(bytes.fromhex(value))
            count += 1
            size += file.stat().st_size
    require(h.hexdigest() == record["files"], "Different image tree "+group)
    return count, size


def check_group(audit, panel, reference, counters, cache):
    group = audit["group"]
    base, bench = RESULTS/"images"/group, RESULTS/"benchmark"/group
    meta, image = [read(base/k) for k in ("protocol.json", "complete.json")]
    protocol, scores = [read(bench/k) for k in ("protocol.json", "complete.json")]
    require(meta["group"] == group and meta["ids"] == panel["ids"] and meta["panel"] == digest(panel)
            and protocol["panel"] == digest(panel) and meta["n"] == scores["n"] == N, group+" panel")
    require(digest(meta) == image["protocol"] == protocol["inputs"] == audit["protocol"]
            and digest(protocol) == scores["protocol"] == audit["score"]
            and digest(scores["hashes"]) == audit["tables"]
            and protocol["archive"] == image["files"], group+" checksums")
    require(protocol["readers"] == list(READERS) and scores["methods"] == meta["methods"]
            and scores["routes"] == meta["routes"] and set(scores["hashes"]) == set(meta["routes"])
            and len(set(meta["methods"])) == len(meta["methods"]) == int(audit["methods"])
            and len(meta["routes"]) == int(audit["routes"]), group+" layout")
    files, size = verify_files(group, meta, image) if cache else (0, 0)
    total = 0
    for rt in meta["routes"]:
        path = bench/(rt+".csv")
        require(sha(path) == scores["hashes"][rt], group+" changed table "+rt)
        indexes = Counter()
        for row in rows(path):
            y, method = int(row["label"]), row["method"]
            idx = indexes[method]
            require(rt == row["route"] and method in meta["methods"] and idx < N, group+" row "+rt)
            sample = (row["sample"], y)
            if method == "raw" and rt == "clean":
                reference["ids"].append(sample)
            require(reference["ids"][idx] == sample, group+" order "+rt)
            z = {r: int(row[r]) for r in READERS}
            z.update({k: float(row[k]) for k in (*METRICS, *(r+"_cos" for r in READERS))})
            require(all(0 <= z[k] < 10 for k in READERS) and all(math.isfinite(a) for a in z.values()),
                    group+" predictions")
            if method == "raw":
                require(group == "foundation" and float(row["linf"]) == 0., group+" original input")
                reference[rt].append(z)
            track(counters, rt, method, y, reference["clean"][idx], reference[rt][idx], z)
            indexes[method] += 1
            total += 1
        require(indexes == {m: N for m in meta["methods"]}, group+" coverage "+rt)
    require(total == int(audit["outputs"]) == image["n"], group+" total")
    return dict(group=group, routes=len(meta["routes"]), methods=len(meta["methods"]), outputs=total,
                decisions=total*len(READERS), cache_blocks=files, cache_bytes=size,
                images=digest(image), scores=digest(scores))


def compare(tag, counters):
    root = RESULTS/"cross_reader"/tag
    checks = Counter()
    layout = [read(RESULTS/"images"/name/"protocol.json") for name in read(DOC/(tag+".json"))["groups"]]
    inputs = [(rt, m) for meta in layout for rt in meta["routes"] for m in meta["methods"]]
    classifications = {(rt, m, reader) for rt, m in inputs for reader in READERS}
    required = dict(same={(rt.split("8_")[1], m, label) for rt, m in inputs if rt.startswith("res8_")
                          for label in ("external4", "fresh3")},
                    own={(rt.split("8_")[1], m, rt.split("8_")[0]) for rt, m in inputs
                         if rt != "clean" and not rt.startswith("res8_")})
    for r in rows(root/"scores.csv"):
        key = r["route"], r["method"], r["reader"]
        require(key in classifications and int(r["n"]) == N, f"Unexpected classification {tag} {key}")
        classifications.remove(key)
        require(key in counters["correct"] and counters["correct"][key] == int(r["correct"]),
                f"Reader total {tag} {key}")
        checks["classification"] += 1
    for field, table, column in (("same", "same_repair", "readers"), ("own", "own_counts", "reader")):
        for r in rows(root/(table+".csv")):
            key = r["attack"], r["method"], r[column]
            require(key in required[field] and int(r["n"]) == N, f"Unexpected repair {tag} {key}")
            required[field].remove(key)
            require(key in counters[field], f"Missing repair {tag} {key}")
            for name, value in counters[field][key].items():
                require(int(r[name]) == value, f"Repair total {tag} {key} {name} {value}")
                checks[field] += 1
    require(not classifications and not any(required.values()), f"Incomplete counts for {tag}")
    return dict(checks)


def audit(tags, cache=False):
    panel = read(RESULTS/"panel/protocol.json")
    groups, results = {}, []
    require(len(set(tags)) == len(tags) and "primary" in tags, "Use primary plus distinct supplemental panels")
    panels = [check_panel(k, groups, panel) for k in tags]
    counters = dict(correct=Counter(), same=defaultdict(Counter), own=defaultdict(Counter))
    reference = defaultdict(list)
    for name in sorted(groups, key=lambda group: (group != "foundation", group)):
        record = check_group(groups[name], panel, reference, counters, cache)
        results.append(record)
        print(name, record["outputs"], record["cache_blocks"], flush=True)
    require(digest([name for name, _ in reference["ids"]]) == panel["ids"]
            and digest([y for _, y in reference["ids"]]) == panel["labels"]
            and len(set(reference["ids"])) == N, "Wrong clean image set")
    require(len(counters["correct"])*N == sum(r["decisions"] for r in results), "Duplicate image methods")
    for p in panels:
        p["recomputed"] = compare(p["tag"], counters)
    return dict(n=N, readers=list(READERS), analysis=sha(Path(__file__)), panels=panels, groups=results,
                totals={k: sum(r[k] for r in results)
                        for k in ("outputs", "decisions", "routes", "methods", "cache_blocks", "cache_bytes")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tags", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--cache", action="store_true", help="Also read every local frozen image payload")
    p.add_argument("--save", action="store_true", help="Write the complete study verification after all checks")
    args = p.parse_args()
    if args.save and (not args.cache or tuple(args.tags) != PANELS):
        p.error("The final checksum record requires all registered panels and the local archives")
    result = audit(args.tags, args.cache)
    if args.save:
        target = RESULTS/"audit.json"
        report = json.dumps(result, ensure_ascii=False, indent=2)+"\n"
        if target.exists() and read(target) != result:
            raise ValueError("Archived checks differ")
        target.write_text(report, encoding="utf-8", newline="\n")
    print(result["totals"])
