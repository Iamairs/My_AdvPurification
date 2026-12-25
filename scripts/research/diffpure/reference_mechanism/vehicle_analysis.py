"""Paired clean/perturbed vehicle readouts, including per-vehicle DDIM and error composition."""
from collections import Counter
import torch

from common import DOC, begin, paths, read_csv, write_rows
from cross_vehicle import get_vv


@torch.no_grad()
def main():
    spec = begin()
    data, records = get_vv(spec)
    net = paths.classifier(spec, "cpu")
    classes = spec["classifier"]["classes"]
    rows = read_csv(DOC/"vehicle_items.csv")
    serials = {(r["name"], r["serial"]) for r in rows}
    assert len(serials) == 7
    soc = read_csv(paths.DOC/"soc_angles.csv")
    assert not serials.intersection((r["name"], r["serial"]) for r in soc)
    sets = {(t, rt): [r for r in rows if r["level"] == t and r["route"] == rt]
            for t in ("180", "220") for rt in ("clean", "pgd")}
    for group in sets.values():
        assert [r["sample"] for r in group] == data["ids"]
        assert [r["serial"] for r in group] == [r["serial"] for r in records]
        assert [int(r["label"]) for r in group] == data["y"].tolist()
    results, confusions, extra = [], [], []
    y = data["y"]
    scores = {f"joint_{t}": {rt: torch.tensor([int(r["joint"]) for r in sets[t, rt]])
                              for rt in ("clean", "pgd")} for t in ("180", "220")}
    for method in ("raw", "nearest"):
        scores[method] = {rt: torch.tensor([int(r[method]) for r in sets["180", rt]]) for rt in ("clean", "pgd")}
    scores["ddim"] = {rt: torch.cat([net(batch).argmax(1) for batch in data[rt].split(24)])
                      for rt in ("clean", "pgd")}
    for i, sid in enumerate(data["ids"]):
        extra.append(dict(sample=sid, label=int(y[i]), clean=int(scores["ddim"]["clean"][i]),
                          pgd=int(scores["ddim"]["pgd"][i])))
    for name, serial in sorted(serials.union({("T72", "all"), ("BMP2", "all")})):
        mask = torch.tensor([r["name"] == name and (serial == "all" or r["serial"] == serial)
                             for r in records])
        assert int(mask.sum()) > 0
        for method, pred in scores.items():
            a, b = [pred[rt][mask] == y[mask] for rt in ("clean", "pgd")]
            results.append(dict(name=name, serial=serial, method=method, n=len(a),
                                clean=int(a.sum()), pgd=int(b.sum()), retained=int((a & b).sum()),
                                lost=int((a & ~b).sum()), rescued=int((~a & b).sum()),
                                clean_pct=round(float(a.double().mean())*100, 4),
                                pgd_pct=round(float(b.double().mean())*100, 4),
                                retention_pct=round(float(b[a].double().mean())*100, 4) if a.any() else ""))
            for rt, value in pred.items():
                counter = Counter(classes[k] for k in value[mask].tolist())
                confusions.append(dict(name=name, serial=serial, method=method, route=rt, n=int(mask.sum()),
                                       **{"to_"+c: counter[c] for c in classes}))
    write_rows(DOC/"vehicle_stability.csv", results)
    write_rows(DOC/"vehicle_confusion.csv", confusions)
    write_rows(DOC/"vehicle_ddim.csv", extra)
    for r in results:
        if r["serial"] in ("all", "a10", "812"):
            print(r["name"], r["serial"], r["method"], r["clean_pct"], r["pgd_pct"])


if __name__ == "__main__":
    main()
