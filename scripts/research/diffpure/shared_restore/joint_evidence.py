"""Count genuine repairs on difficult shared inputs separately from correct classifications retained."""
import argparse
import json
from pathlib import Path

import numpy as np

import alignment
import cross_reader as cross
import tables


def events(y, clean, raw, z, readers):
    """Align the damaged, improved and newly correct events by query AND by reader."""
    full, local = alignment.improved(raw, z)
    five = full & local
    before, initial, after = [np.stack([v[k] == y for k in readers]) for v in (raw, clean, z)]
    closer = np.stack([z[k+"_cos"] > raw[k+"_cos"] for k in readers])
    retrieved = np.stack([z[k+"_rank"] == 1 for k in readers])
    earlier = np.stack([raw[k+"_rank"] == 1 for k in readers])
    damaged = initial & ~before
    repairs = damaged & after
    threshold = 3
    return dict(five=five, right_and_closer=five & ((after & closer).sum(0) >= threshold),
                single_damage=damaged.any(0), two_damage=damaged.sum(0) >= 2,
                repaired_once=five & (repairs & closer).any(0),
                repaired_twice=five & ((repairs & closer).sum(0) >= 2),
                lost_once=(before & ~after).any(0), lost_twice=(before & ~after).sum(0) >= 2,
                all_repaired=five & damaged.any(0) & (~damaged | (after & closer)).all(0),
                three_top1=five & ((retrieved & after).sum(0) >= threshold),
                top1_possible=(~earlier).any(0), top1_gained=five & (retrieved & ~earlier).any(0),
                top1_lost=(~retrieved & earlier).any(0))


def own_events(y, clean, raw, z, reader):
    whole, local = alignment.improved(raw, z)
    damaged = (clean[reader] == y) & (raw[reader] != y) & (raw["rmse"] > 0)
    repaired = damaged & (z[reader] == y)
    closer = z[reader+"_cos"] > raw[reader+"_cos"]
    five = whole & local
    return dict(damaged=damaged, repaired=repaired, five=five, repaired_five=repaired & five,
                repaired_five_closer=repaired & five & closer,
                top1=(z[reader+"_rank"] == 1), better_rank=(z[reader+"_rank"] < raw[reader+"_rank"]),
                worse_rank=(z[reader+"_rank"] > raw[reader+"_rank"]),
                closer=closer, correct=(z[reader] == y))


def summarize(ids, values, plan):
    out = cross.DEST/plan["tag"]
    y = np.array([label for _, label in ids])
    weights = tables.paired_weights(y)
    clean = values["clean", "raw"]
    same, own, by_model, tags, vectors, paired = [], [], [], [], [], []
    def add(mask, a, b, event):
        delta = (a.astype(float)-b.astype(float))*100.
        tags.append(dict(**mask, metric=event, n=len(y), better=int((delta > 0).sum()), worse=int((delta < 0).sum())))
        vectors.append(delta)
        if len(tags) >= 96:
            paired.extend(tables.effects(tags, vectors, weights))
            tags.clear()
            vectors.clear()
    def entry(v):
        return {key: int(data.sum()) for key, data in v.items()}
    for atk in cross.ATTACKS:
        ref = "res8_"+atk
        methods = sorted(m for rt, m in values if rt == ref)
        for readers, label in ((cross.OTHERS, "external4"), (cross.FRESH, "fresh3")):
            panels, source = {}, {}
            for m in methods:
                record = dict(attack=atk, method=m, readers=label, n=len(y))
                ev = events(y, clean, values[ref, "raw"], values[ref, m], readers)
                same.append(dict(**record, **entry(ev)))
                panels[m] = ev
                data = []
                for name in readers:
                    rt = name+"8_"+atk
                    if (rt, m) not in values:
                        continue
                    d = own_events(y, clean, values[rt, "raw"], values[rt, m], name)
                    if label == "external4":
                        by_model.append(dict(attack=atk, method=m, reader=name, n=len(y), **entry(d)))
                    data.append(d)
                if len(data) != len(readers):
                    continue
                averaged = {k: np.mean([e[k] for e in data], axis=0) for k in data[0]}
                source[m] = averaged
                own.append(dict(**record, **{k: round(float(a.mean())*100, 6) for k, a in averaged.items()}))
            for a, b in plan["comparisons"]:
                for mode, dictionary, keys in (("same", panels, ("five", "right_and_closer", "repaired_once",
                                                                 "repaired_twice", "lost_once", "three_top1")),
                                               ("own", source, ("repaired_five", "repaired_five_closer",
                                                                "five", "closer", "top1", "correct"))):
                    if a not in dictionary or b not in dictionary:
                        continue
                    mask = dict(attack=atk, readers=label, input=mode, method=a, baseline=b)
                    for key in keys:
                        add(mask, dictionary[a][key], dictionary[b][key], key)
    if tags:
        paired.extend(tables.effects(tags, vectors, weights))
    for k, rows in (("same_repair", same), ("own_repair", own), ("own_counts", by_model),
                    ("repair_paired", paired)):
        tables.write(out/(k+".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    request = json.loads((tables.DOC.parents[4]/p.parse_args().plan).read_text(encoding="utf-8-sig"))
    summarize(*cross.resolve(request["groups"]), request)
