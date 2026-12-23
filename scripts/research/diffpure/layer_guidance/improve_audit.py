"""Audit paired decisions and distinguish conditional mistakes from certificate failures."""
import csv

from experiment import DOC, ROOT, init, json_hash, load, read, source, write_rows
from improve_bank import DEST, OUT, restore_selected, t
import adaptive
from summarize_adaptive import verify_batch, check_cohort


def index(path, fields, **filters):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if all(r[k] == v for k, v in filters.items()):
                key = tuple(r[k] for k in fields)
                if key in result:
                    raise ValueError(f"Duplicate key {key}")
                result[key] = r
    return result


def main():
    init("cpu", .1)
    spec = source()
    tag = "direct_det_n20_b4_eot2"
    meta = read(DEST/"direct_protocol.json")
    cfg = read(DOC/tag/"protocol.json")
    ids = cfg["ids"]
    origins = meta["candidates"]
    if (cfg != meta["previous"] or json_hash(spec) != cfg["source"]
            or origins != ["bank", "endpoint", "gated", "inside", "ddim", "continuous"]):
        raise ValueError("Mismatched paired experiment")
    data, cohort = adaptive.cohort(spec, len(ids))
    if ids != cohort:
        raise ValueError("Different stratified sample")
    check_cohort(spec, cfg, data, ids)
    banks, choice = restore_selected(spec)
    net = t.TemplateClassifier(banks[choice])
    static = index(DEST/"verification_images.csv", ["sample"], stage="test", name=choice)
    keys = ["sample", "origin"]
    old = index(DOC/tag/"cross.csv", keys)
    gated = index(DOC/tag/"bounds.csv", ["sample"], origin="gated")
    cross = index(DEST/"cross.csv", keys)
    direct = index(DEST/"direct.csv", ["sample"])
    if (set(cross) != {(s, o) for s in ids for o in origins} or
            set(old) != {(s, o) for s in ids for o in origins[:-1]}):
        raise ValueError("Incomplete paired replay")
    for key, r in old.items():
        if any(cross[key][k] != r[k] for k in ("label", "bank", "endpoint", "gated")):
            raise ValueError(f"Original outputs changed for {key}")
    elapsed, peak = 0., 0.
    for o in origins:
        for j in range(0, len(ids), cfg["batch"]):
            sl = slice(j, j+cfg["batch"])
            if o == "continuous":
                rec = load(OUT/"direct"/f"{j:03d}.pt", [json_hash(meta), j])
                elapsed += rec["seconds"]
                peak = max(peak, rec["peak"])
            else:
                rec = load(ROOT/tag/o/f"{j:03d}.pt", [json_hash(cfg), o, j])
            verify_batch(rec, data["raw"][sl], data["y"][sl], ids[sl], cfg["config"]["epsilon"])
            pred = net(rec["adv"]).argmax(1)
            for i, sid in enumerate(ids[sl]):
                r = cross[sid, o]
                label = int(rec["y"][i])
                if (int(r["selected"]) != int(pred[i]) or int(r["label"]) != label or
                        int(static[sid,]["label"]) != label or
                        (static[sid,]["status"] == "robust" and int(pred[i]) != label)):
                    raise ValueError("Inconsistent static decision")
                if o == "continuous":
                    d = direct[sid,]
                    if (d["adaptive"] != r[o] or any(int(d[k]) != int(v[i]) for k, v in rec["pred"].items())
                            or float(d["grad"]) != float(rec["grad"][i]) or
                            float(d["linf"]) != float(rec["linf"][i])):
                        raise ValueError("Mismatched continuous output")
    rows = []
    summary = index(DEST/"cross_summary.csv", ["method"])
    for sid in ids:
        g = gated[sid,]
        off = float(g["clean_bound"]) > 0 >= float(g["adv_bound"])
        r = cross[sid, "gated"]
        row = dict(sample=sid, label=int(g["label"]), switched_off=int(off),
                   gated_on_gated=int(r["gated"] == r["label"]),
                   new_on_gated=int(r["continuous"] == r["label"]),
                   verified=int(static[sid,]["status"] == "robust"))
        for k, in summary:
            for n in (5, 6):
                row[f"{k}_{n}"] = int(all(cross[sid, o][k] == g["label"] for o in origins[:n]))
        rows.append(row)
    for (k,), expected in summary.items():
        for n in (5, 6):
            if sum(r[f"{k}_{n}"] for r in rows) != int(expected[f"joint{n}"]):
                raise ValueError("Inconsistent aggregate")
    write_rows(DEST/"audit.csv", rows)
    print("seconds", round(elapsed, 2), "peak", peak)
    for name in ("clean", "pgd", "aa", "adaptive"):
        print(name, sum(r[name] == r["label"] for r in direct.values()))
    for subset in (rows, [r for r in rows if r["switched_off"]], [r for r in rows if r["verified"]]):
        print(len(subset), {k: sum(r[k] for r in subset) for k in rows[0] if k not in ("sample", "label")})


if __name__ == "__main__":
    main()
