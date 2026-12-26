"""Paired recovery under a change in amplitude or vehicle serial, using only existing tables."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

import alignment
import cross_reader as cross
import other_table
import tables


ROOT = tables.DOC/"generalization"/"primary"
DEST = ROOT/"comparison"
READERS = cross.OTHERS


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(record):
    encoded = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def secondary(name):
    folder = ROOT/name
    protocol = read(folder/"protocol.json")
    done = read(folder/"complete.json")
    source = read(tables.DOC/"secondary"/(name+".json"))
    if (done["protocol"] != digest(protocol) or protocol["inputs"] != digest(source)
            or protocol["plan"] != digest(read(tables.DOC.parent/"primary.json"))
            or protocol["name"] != name or set(source["routes"]) != set(done["hashes"])):
        raise ValueError("Unmatched cohort definition")
    ids, values = other_table.load(folder)
    methods = [m for block in protocol["methods"].values() for m in block]
    if (len(methods) != 9 or len(set(methods)) != 9 or digest([p for p, _ in ids]) != source["ids"]
            or digest([y for _, y in ids]) != source["labels"]
            or set(values) != {(k, m) for k in source["routes"] for m in methods}):
        raise ValueError("Unpaired query list")
    return ids, values, methods, source


def populations(ids, expected):
    serial = np.array([s.split("/")[0] for s, _ in ids])
    if Counter(serial) != {k.replace("_", "-").upper(): n for k, n in expected.items()}:
        raise ValueError("Invalid vehicle serial coverage")
    return {"all": np.ones(len(ids), bool), **{k: serial == k for k in sorted(set(serial))}}


def events(y, clean, raw, z):
    changed = raw["rmse"] > 0
    before, initial, after = [np.stack([v[k] == y for k in READERS]) for v in (raw, clean, z)]
    closer = np.stack([z[k+"_cos"] > raw[k+"_cos"] for k in READERS])
    damaged = (initial & ~before) & changed
    fixed = damaged & after & closer
    r_damaged = (clean["res"] == y) & (raw["res"] != y) & changed
    r_fixed = r_damaged & (z["res"] == y)
    two = (z["rmse"] < raw["rmse"]) & (z["ssim"] > raw["ssim"])
    four = two & (z["bright_iou"] > raw["bright_iou"]) & (z["edge_cos"] > raw["edge_cos"])
    restored = fixed.sum(0) >= 2
    lost = (before & ~after).any(0)
    return dict(changed=changed, both=two, four=four, r_damaged=r_damaged,
                r_correct=z["res"] == y, r_fixed=r_fixed, r_fixed_two=r_fixed & two,
                r_fixed_worse=r_fixed & (z["rmse"] > raw["rmse"]),
                two_damaged=damaged.sum(0) >= 2, two_fixed_closer=restored,
                joint_two=restored & two, joint_four=restored & four,
                joint_two_no_loss=restored & two & ~lost, any_loss=lost,
                r_lost=(raw["res"] == y) & (z["res"] != y))


def summarize(ids, groups, clean, blocks, route, panel, methods):
    y = np.array([a for _, a in ids])
    raw = blocks[route, "raw"]
    rows = []
    for method in methods:
        z = blocks[route, method]
        flags = events(y, clean, raw, z)
        dot, cos, ok = alignment.geometry(raw, z)
        power = z["displacement"]**2
        acc = np.mean([z[r] == y for r in READERS], axis=0)*100
        for serial, keep in groups.items():
            n = int(keep.sum())
            def mean(x):
                return round(float(x[keep].mean()), 6)
            stats = dict(panel=panel, route=route, serial=serial, method=method, n=n)
            stats.update({k: int(v[keep].sum()) for k, v in flags.items()})
            if not (stats["joint_four"] <= stats["joint_two"] <= stats["two_fixed_closer"]
                    <= stats["two_damaged"] <= stats["changed"] <= n):
                raise ValueError("Incorrect repair denominator")
            scale = power[keep].sum()
            stats.update(external=mean(acc), rmse=mean(z["rmse"]), ssim=mean(z["ssim"]),
                         displacement=mean(z["displacement"]), mse_reduction=mean(2*dot-power),
                         cos_n=int((ok & keep).sum()),
                         cosine=round(float(cos[ok & keep].mean()), 7) if (ok & keep).any() else "",
                         ls_factor=round(float(dot[keep].sum()/scale), 7) if scale > 0 else "")
            rows.append(stats)
    return rows


def main():
    half_ids, half, methods, _ = secondary("half")
    ids, main_archive = cross.resolve(["foundation", "reconstruct", "selected"])
    if half_ids != ids:
        raise ValueError("SOC order mismatch")
    clean = main_archive["clean", "raw"]
    all_rows = []
    for attack in cross.ATTACKS:
        for scale, archive in ((8, main_archive), (4, half)):
            rt = f"res{scale}_{attack}"
            all_rows.extend(summarize(ids, {"all": np.ones(len(ids), bool)}, clean, archive, rt, "soc", methods))
    vid, vehicle, vm, source = secondary("vehicle")
    if vm != methods:
        raise ValueError("Different methods")
    groups = populations(vid, source["input"]["counts"])
    for rt in ("clean", "pgd"):
        all_rows.extend(summarize(vid, groups, vehicle["clean", "raw"], vehicle, rt, "vehicle", vm))
    tables.write(DEST/"repair.csv", all_rows)
    meta = dict(analysis=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                inputs={k: digest(read(ROOT/k/"complete.json")) for k in ("half", "vehicle")},
                references={k: digest(read(tables.DOC/"benchmark"/k/"complete.json"))
                            for k in ("foundation", "reconstruct", "selected")},
                rows=len(all_rows), sha256=hashlib.sha256((DEST/"repair.csv").read_bytes()).hexdigest(),
                external=list(READERS), scope="posthoc, same ResNet input, two or four global criteria only")
    (DEST/"verified.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8", newline="\n")
    print("verified secondary rows", len(all_rows))


if __name__ == "__main__":
    main()
