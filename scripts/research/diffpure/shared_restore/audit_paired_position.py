"""Recompute the ten panels and verify only the four new payloads alongside the intact nine-panel report."""
import argparse
import json
from pathlib import Path

import audit_results as audit


TAG = "paired_position"
NEW = {"paired_uniform", "paired_anchor", "paired_symmetric", "paired_combined"}
TOTALS = ("outputs", "decisions", "routes", "methods", "cache_blocks", "cache_bytes")


def add_payloads(result, previous, cache):
    audit.require(result["panels"][:-1] == previous["panels"] and result["panels"][-1]["tag"] == TAG,
                  "Changed prior panels")
    for field in ("analysis", "readers", "n"):
        audit.require(result[field] == previous[field], "Changed "+field)
    old = {r["group"]: r for r in previous["groups"]}
    groups = {r["group"]: r for r in result["groups"]}
    audit.require(len(groups) == len(result["groups"]) and len(old) == len(previous["groups"])
                  and not old.keys() & NEW and old.keys() | NEW == groups.keys(), "Different added groups")
    for key, record in old.items():
        check = groups[key]
        for field in ("cache_blocks", "cache_bytes"):
            check[field] = record[field]
        audit.require(check == record, "Old group changed "+key)
    for field in TOTALS:
        audit.require(sum(r[field] for r in old.values()) == previous["totals"][field], "Changed old total")
    for key in sorted(NEW):
        r = groups[key]
        audit.require(r["outputs"] == audit.N*11 and r["routes"] == 11 and r["methods"] == 1, key)
        if cache:
            path = audit.RESULTS/"images"/key
            meta, done = [audit.read(path/f) for f in ("protocol.json", "complete.json")]
            audit.require(audit.digest(done) == r["images"] and audit.digest(meta) == done["protocol"], key)
            r["cache_blocks"], r["cache_bytes"] = audit.verify_files(key, meta, done)
            print("new payload", key, r["cache_blocks"], flush=True)
    records = [groups[k] for k in sorted(NEW)]
    added = {k: sum(r[k] for r in records) for k in TOTALS}
    total = {k: previous["totals"][k]+added[k] for k in TOTALS}
    for k in TOTALS[:4]:
        audit.require(result["totals"][k] == total[k], "Inconsistent total "+k)
    return dict(extension=TAG, previous=audit.digest(previous), analysis=audit.sha(Path(__file__)),
                panel=result["panels"][-1], groups=records, added=added, totals=total)


def main(cache, save):
    previous = audit.read(audit.RESULTS/"audit.json")
    result = audit.audit([*audit.PANELS, TAG])
    report = add_payloads(result, previous, cache)
    path = audit.RESULTS/"audit_paired_position.json"
    if path.exists():
        existing = audit.read(path)
        # Without local image archives, only check data and hashes available in Git.
        for key in ("extension", "previous", "analysis", "panel"):
            audit.require(report[key] == existing[key], "Different archive "+key)
        if not cache:
            for a, b in zip(report["groups"], existing["groups"], strict=True):
                audit.require(all(v == b[k] for k, v in a.items() if not k.startswith("cache_")), "Mismatch")
            for field in ("totals", "added"):
                audit.require(all(report[field][k] == existing[field][k] for k in TOTALS[:4]), "Different totals")
        else:
            audit.require(report == existing, "Different archive")
    if save:
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8", newline="\n")
    print("verified", {k: report["totals"][k] for k in (TOTALS if cache else TOTALS[:4])}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", action="store_true", help="Also verify all new local image payloads")
    p.add_argument("--save", action="store_true", help="Write a separate extension report")
    args = p.parse_args()
    if args.save and not args.cache:
        p.error("Saving an extension requires the four local archives")
    main(args.cache, args.save)
