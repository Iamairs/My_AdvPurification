"""Direct evaluation of the frozen shrinkage rule and paired replay of the seventh input."""
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (atomic_json, file_hash, gpu_memory, init, json_hash, load, paths, read,
                        restore, save, source, write_rows)
from improve_bank import DEST, OUT, cg, restore_selected, t
from improve_audit import index
from improve_shrink import predict, shrink
import adaptive
from data import valid
from summarize_adaptive import check_cohort, verify_batch
from advpur.common.attacks import pgd


class ShrunkGuidance(cg.Continuous):
    def edit(self, x, z):
        return shrink.shrink_edit(self.bank(x), z, super().edit(x, z))[0]


@torch.no_grad()
def replay(original, x, seed, repeats):
    torch.manual_seed(seed)
    a = b = 0
    for _ in range(repeats):
        noise = torch.randn_like(x)
        torch.randn_like(x)
        u, v, weight = predict(original, x, cg.ddim(original.pur, x, noise))
        a, b = a + u, b + v
    return (a/repeats).argmax(1).cpu(), (b/repeats).argmax(1).cpu(), weight.cpu()


def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device, .068)
    spec = source()
    prev = read(DEST/"direct_protocol.json")
    frozen = read(DEST/"shrink_protocol.json")
    cfg = prev["previous"]
    data, ids = adaptive.cohort(spec, len(cfg["ids"]))
    if (cfg["device"] != device or ids != cfg["ids"] or json_hash(spec) != cfg["source"]
            or frozen["direct"] != json_hash(prev) or frozen["witness"]["bank"] != file_hash(OUT/"banks.pt")
            or file_hash(Path(pgd.__file__)) != cfg["code"]["pgd.py"]):
        raise ValueError("Reference protocol changed")
    for p in (Path(cg.__file__), Path(shrink.__file__), Path(__file__).with_name("improve_shrink.py")):
        if frozen["sources"][p.name] != file_hash(p):
            raise ValueError("Changed rule")
    check_cohort(spec, cfg, data, ids)
    refs = restore(spec, device)
    banks, choice = restore_selected(spec)
    args = (refs.base, t.TemplateClassifier(banks[choice]), refs.centroids, paths.purifier(spec, device))
    net, original = [cls(*args).to(device).eval() for cls in (ShrunkGuidance, cg.Continuous)]
    meta = dict(rule=json_hash(frozen), direct=json_hash(prev), code=file_hash(Path(__file__)))
    paths.write_once(OUT/"seventh.json", meta)
    prior = index(DEST/"shrink_images.csv", ["sample", "route"])
    rows = []
    peak = elapsed = 0
    for j in range(0, len(ids), cfg["batch"]):
        sl = slice(j, j+cfg["batch"])
        x, y = data["raw"][sl].to(device), data["y"][sl].to(device)
        key = [json_hash(meta), j]
        path = OUT/"seventh"/f"{j:03d}.pt"
        if not valid(path, key):
            start = time.monotonic()
            grad = adaptive.check(net, x, y, cfg["check"]+j)
            torch.manual_seed(cfg["search"]+j)
            adv = pgd.pgd_eot(net, x, y, cfg["config"])
            pred = adaptive.score(net, dict(clean=x, pgd=data["raw_pgd"][sl].to(device),
                    aa=data["raw_aa"][sl].to(device), adaptive=adv), y, cfg["decision"]+j, cfg["repeats"])
            save(path, dict(ids=ids[sl], y=y.cpu(), grad=grad, adv=adv.cpu(), pred=pred,
                           seconds=round(time.monotonic()-start, 2), peak=gpu_memory(device),
                           linf=(adv-x).abs().flatten(1).amax(1).cpu()), key)
        rec = load(path, key)
        verify_batch(rec, x.cpu(), y.cpu(), ids[sl], cfg["config"]["epsilon"])
        elapsed += rec["seconds"]
        peak = max(peak, rec["peak"])
        adv = rec["adv"].to(device)
        first, second, weight = replay(original, adv, cfg["decision"]+j, cfg["repeats"])
        if not torch.equal(second, rec["pred"]["adaptive"]):
            raise ValueError("Prediction changed on paired replay")
        bank = original.bank(adv).argmax(1)
        for i, sid in enumerate(ids[sl]):
            row = dict(sample=sid, label=int(y[i]), grad=float(rec["grad"][i]), linf=float(rec["linf"][i]),
                       weight=float(weight[i]), selected=int(bank[i]), continuous=int(first[i]),
                       **{k:int(v[i]) for k,v in rec["pred"].items()})
            for k, last in (("continuous", "continuous"), ("shrink", "adaptive")):
                joint = all(int(prior[sid, o][k]) == row["label"] for o in prev["candidates"])
                row[k+"_6"] = int(joint)
                row[k+"_7"] = int(joint and row[last] == row["label"])
            rows.append(row)
        print(j, rec["seconds"], peak, sum(r["adaptive"] == r["label"] for r in rows), flush=True)
    stats = {k:sum(r[k] == r["label"] for r in rows) for k in ("clean","pgd","aa","adaptive","continuous","selected")}
    stats.update({k:sum(r[k] for r in rows) for k in ("continuous_6","continuous_7","shrink_6","shrink_7")})
    write_rows(DEST/"seventh.csv", rows)
    atomic_json(DEST/"seventh.json", dict(**meta, counts=stats, peak=peak, seconds=round(elapsed, 2)))
    print(stats)


if __name__ == "__main__":
    main(sys.argv[1])
