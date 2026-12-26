"""Within-reader, within-instance test of the source effect, conditional on both inputs being damaged."""
import hashlib
import json

import numpy as np

import alignment
import cross_reader as cross
import tables


DEST = tables.DOC/"source_gap"
METHODS = ("raw", "pixel", "integrated", "swap_self", "swap_off", "recognition", "agree", "balanced", "pair")


def responses(clean, raw, restored, y, reader):
    before = raw[reader] == y
    damaged = (clean[reader] == y) & ~before & (raw["rmse"] > 0)
    accurate = restored[reader] == y
    improved = restored[reader+"_cos"] > raw[reader+"_cos"]
    full, local = alignment.improved(raw, restored)
    return dict(correct=accurate, loss=before & ~accurate, damaged=damaged, repair=accurate & damaged,
                closer=improved & damaged, five=full & local & damaged,
                strict=accurate & damaged & improved & full & local)


def margins(clean, raw, restored, subset, reader):
    k = reader+"_gap"
    c, x, z = [v[k][subset] for v in (clean, raw, restored)]
    if not len(c) or np.any(c <= x) or np.any(x > 0) or np.any(c < 0):
        raise ValueError("Check margins of affected examples")
    target = -x/(c-x)
    actual = (z-x)/(c-x)
    if np.any((z > 0) != (actual > target)):
        raise ValueError("Rounding or ambiguous margin")
    return dict(clean_gap=float(np.median(c)), before_gap=float(np.median(x)), after_gap=float(np.median(z)),
                needed=float(np.median(target)), restored=float(np.median(actual)),
                improved=int((actual > 0).sum()), positive=int((actual > target).sum()))


def matched(clean, left, right, y, reader):
    a, b = [responses(clean, raw, out, y, reader) for raw, out in (left, right)]
    mask = a["damaged"] & b["damaged"]
    common = dict(n=len(y), common=int(mask.sum()))
    rows = []
    for case, (raw, result), flags in zip(("res", "own"), (left, right), (a, b)):
        stats = margins(clean, raw, result, mask, reader)
        counts = {k: int((flags[k] & mask).sum()) for k in ("repair", "strict", "closer", "five")}
        if counts["repair"] != stats["positive"]:
            raise ValueError("Rounded score conflicts with correct label")
        rows.append(dict(**common, source=case, **counts, **stats))
    return rows, mask, a, b


def main():
    report = json.loads((cross.DEST/"primary/verified.json").read_text(encoding="utf-8-sig"))
    compiled = cross.DEST/"primary/scores.csv"
    if hashlib.sha256(compiled.read_bytes()).hexdigest() != report["hashes"]["scores"]:
        raise ValueError("Unexpected comparison archive")
    scores = {(r["route"], r["method"], r["reader"]): int(r["correct"]) for r in tables.read_rows(compiled)}
    ids, values = cross.resolve(["foundation", "selected", "reconstruct"])
    y = np.array([label for sid, label in ids])
    clean = values["clean", "raw"]
    matrix, paired, changes = [], [], []
    for attack in cross.ATTACKS:
        for reader in cross.NAMES:
            for source in cross.NAMES:
                route = source+"8_"+attack
                raw = values[route, "raw"]
                for method in METHODS:
                    image = values[route, method]
                    flags = responses(clean, raw, image, y, reader)
                    stats = {k: int(v.sum()) for k, v in flags.items()}
                    if stats["correct"] != scores[route, method, reader]:
                        raise ValueError("Different headline result")
                    matrix.append(dict(attack=attack, reader=reader, source=source, method=method,
                                       n=len(y), **stats))
            if reader == "res":
                continue
            left, right = ("res8_"+attack, reader+"8_"+attack)
            items = []
            for method in METHODS:
                data = [(values[rt, "raw"], values[rt, method]) for rt in (left, right)]
                rows, mask, a, b = matched(clean, *data, y, reader)
                tag = dict(attack=attack, reader=reader, method=method)
                paired.extend(dict(**tag, **r) for r in rows)
                for k in ("repair", "strict", "closer", "five"):
                    items.append((dict(**tag, metric=k, n=int(mask.sum())),
                                  (a[k].astype(float)-b[k].astype(float))[mask]*100))
            if any(len(x) != int(mask.sum()) for _, x in items):
                raise ValueError("Changes to damage denominator")
            stats, diffs = zip(*items)
            changes.extend(tables.effects(stats, diffs, tables.paired_weights(y[mask])))
    for name, result in (("matrix", matrix), ("matched", paired), ("paired", changes)):
        tables.write(DEST/(name+".csv"), result)
        print(name, len(result))


if __name__ == "__main__":
    main()
