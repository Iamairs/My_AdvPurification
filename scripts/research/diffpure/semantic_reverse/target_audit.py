"""What would exact recovery of the same-noise clean trajectory achieve? No model calls."""
from collections import defaultdict

import torch

import cohort as c
from cohort import s
import noise_pair as draws
import summarize as tables

METHODS = ("single_180", "anti_180", "single_20", "anti_20")


def decompose(clean, observed, teacher, actual):
    b = (teacher.double()-clean.double()).flatten(1)*255
    h = (actual.double()-teacher.double()).flatten(1)*255
    d = (observed.double()-clean.double()).flatten(1)*255

    def inner(x, y):
        return (x*y).mean(1)
    if not (inner(d, d) > 0).all():
        raise ValueError("A zero perturbation cannot be projected")
    values = dict(clean_mse=inner(b, b), input_mse=inner(d, d), paired_mse=inner(h, h),
                  interaction=2*inner(b, h), actual_mse=inner(b+h, b+h),
                  paired_projection=inner(h, d)/inner(d, d))
    torch.testing.assert_close(values["clean_mse"]+values["paired_mse"]+values["interaction"],
                               values["actual_mse"], rtol=1e-10, atol=1e-10)
    return {k: v.tolist() for k, v in values.items()}


def main():
    torch.set_num_threads(2)
    src = s.read(draws.DEST/"protocol.json")
    if s.sha(draws.__file__) != src["code"]["noise_pair"]:
        raise ValueError("Different paired noise run")
    groups = tables.read("noise")
    rows = []
    for j in range(0, len(src["index"]), s.BS):
        sl = slice(j, j+s.BS)
        packet = s.load(draws.ROOT/f"{j:04d}.pt", [s.json_hash(src), j])
        ids = packet["ids"]
        clean = packet["images"]["clean"]
        for rt, reader in (("pgd", "res"), ("old", "other")):
            current = packet["images"][rt]
            inp = groups[rt, "raw"]
            for method in METHODS:
                target, image = groups["clean", method], groups[rt, method]
                if not all(d["ids"][sl] == ids for d in (target, image, inp)):
                    raise ValueError("Wrong pairing")
                out = decompose(clean["raw"], current["raw"], clean[method], current[method])
                for i, sid in enumerate(ids):
                    k = j+i
                    five = all((target[col][k]-inp[col][k])*(1 if col == "ssim" else -1) > 0 for col in c.METRICS)
                    rows.append(dict(route=rt, method=method, sample=sid, target_read=int(target[reader][k]),
                                     actual_read=int(image[reader][k]), target_five=int(five),
                                     **{key: round(v[i], 9) for key, v in out.items()}))
    summary = defaultdict(list)
    for r in rows:
        summary[r["route"], r["method"]].append(r)
    result = []
    for (rt, method), group in summary.items():
        n = len(group)
        if n != len(src["index"]) or len(set(g["sample"] for g in group)) != n:
            raise ValueError("Unpaired draws")
        stats = {k: round(sum(g[k] for g in group)/n, 8) for k in out}
        result.append(dict(route=rt, method=method, n=n, target_read=sum(g["target_read"] for g in group),
                           target_and_five=sum(g["target_read"]*g["target_five"] for g in group),
                           actual_read=sum(g["actual_read"] for g in group), **stats))
        print(rt, method, result[-1]["target_and_five"], *(round(v, 3) for v in stats.values()))
    s.write_rows(c.DOC/"target/items.csv", rows)
    s.write_rows(c.DOC/"target/scores.csv", result)
    s.paths.write_once(c.DOC/"target/protocol.json", dict(parent=s.json_hash(src), rows=s.sha(draws.DEST/"items.csv"),
                       code=s.signatures(__file__, tables.__file__, c.__file__), diagnosis="clean-oracle only"))


if __name__ == "__main__":
    main()
