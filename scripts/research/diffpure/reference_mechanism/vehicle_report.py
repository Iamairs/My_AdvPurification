"""Vehicle-level generalization summaries. Never count multiple views as independent vehicles."""
from collections import defaultdict
from statistics import mean, stdev

from common import DOC, read_csv, write_rows

CLASS = {"1": "BMP2", "7": "T72"}
SEEDS = (2501, 2502, 2503)


def paired_soc():
    neighbors = {(r["sample"], r["route"]): r for r in read_csv(DOC/"neighbor_items.csv")
                 if r["split"] == "test" and r["label"] in CLASS}
    mlp = {(r["sample"], r["route"]): r for r in read_csv(DOC/"embedding_items.csv")
           if r["split"] == "test" and r["label"] in CLASS}
    rows = []
    for r in read_csv(DOC/"layers_items.csv"):
        key = r["sample"], r["route"]
        if r["method"] != "dm_180" or r["label"] not in CLASS or r["route"] not in ("clean", "pgd"):
            continue
        n = neighbors[key]
        assert n["label"] == r["label"] == mlp[key]["label"] and r["layer_123"] == n["krr"]
        rows.append(dict(name=CLASS[r["label"]], label=r["label"], route=r["route"], sample=r["sample"],
                         joint=n["krr"], layer4=r["layer_4"], nearest=n["knn1"], similarity=n["similarity"],
                         **{f"mlp_{i}": mlp[key][f"mlp_{s}"] for i, s in enumerate(SEEDS)}))
    assert len(rows) == 2*(195+196)
    return rows


def summarize(rows, domain, name, serial, level, route):
    assert len(set(r["sample"] for r in rows)) == len(rows)
    def rate(key):
        return 100*sum(r["label"] == r[key] for r in rows)/len(rows)
    rates = [rate(f"mlp_{i}") for i in range(3)] if level == 180 else []
    return dict(domain=domain, level=level, route=route, name=name, serial=serial, n=len(rows),
                similarity=round(mean(float(r["similarity"]) for r in rows), 6),
                joint=round(rate("joint"), 4), layer4=round(rate("layer4"), 4),
                nearest=round(rate("nearest"), 4),
                mlp=round(mean(rates), 4) if rates else "", sd=round(stdev(rates), 4) if rates else "")


def main():
    groups = defaultdict(list)
    for row in paired_soc():
        groups["soc", row["name"], "all", 180, row["route"]].append(row)
    for row in read_csv(DOC/"vehicle_items.csv"):
        assert CLASS[row["label"]] == row["name"]
        for serial in ("all", row["serial"]):
            groups["vv", row["name"], serial, int(row["level"]), row["route"]].append(row)
    output = [summarize(group, *key) for key, group in groups.items()]
    for level in (180, 220):
        for rt in ("clean", "pgd"):
            serials = [r for r in output if r["domain"] == "vv" and r["level"] == level
                       and r["serial"] != "all" and r["route"] == rt]
            assert len(serials) == 7 and sum(r["n"] for r in serials) == 3569
            print(level, rt, "serial macro", round(mean(r["joint"] for r in serials), 2),
                  "range", min(r["joint"] for r in serials), max(r["joint"] for r in serials))
    write_rows(DOC/"vehicle_serial.csv", output)


if __name__ == "__main__":
    main()
