"""Reproduce the intervention totals and paired effects, including matched energy controls."""
import hashlib
import json
import sys
import numpy as np

import tables
import cross_reader as cross

PARTS = ("raw", "full", "toward", "remainder", "only_near", "except_near", "withdraw", "withdraw_matched",
         "withdraw_shift")
EFFECTS = (("full", "raw"), ("toward", "raw"), ("full", "remainder"), ("full", "withdraw"),
           ("withdraw_shift", "withdraw_matched"), ("only_near", "raw"), ("full", "except_near"))


def contrasts(x, name, y):
    out = {}
    for key in PARTS:
        out[key] = (x[name+"_"+key] == y).astype(float)*100
    changes = {a+"_minus_"+b: out[a]-out[b] for a, b in EFFECTS}
    changes["contribution_toward"] = .5*(out["toward"]-out["raw"]+out["full"]-out["remainder"])
    changes["contribution_rest"] = .5*(out["remainder"]-out["raw"]+out["full"]-out["toward"])
    changes["contribution_near"] = .5*(out["only_near"]-out["raw"]+out["full"]-out["except_near"])
    changes["contribution_outside"] = .5*(out["except_near"]-out["raw"]+out["full"]-out["only_near"])
    changes["matched_gap"] = x[name+"_gap_withdraw_shift"]-x[name+"_gap_withdraw_matched"]
    for a, b in (("toward", "rest"), ("near", "outside")):
        np.testing.assert_allclose(changes["contribution_"+a]+changes["contribution_"+b],
                                   out["full"]-out["raw"], rtol=0, atol=1e-8)
    return out, changes


def main(name):
    folder = tables.DOC/"explain"/name
    info = json.loads((folder/"protocol.json").read_text(encoding="utf-8-sig"))
    complete = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    by, score, tags, diffs, paired, means, vectors = None, [], [], [], [], [], {}
    checked = 0
    for route in info["routes"]:
        path = folder/(route+".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != complete["hashes"][route]:
            raise ValueError("Invalid archive")
        readers = cross.NAMES if route.startswith("res8_") else ("res", route.split("8_")[0])
        predicted = [a+"_"+b for a in readers for b in PARTS]
        extra = ["unchanged", "area", "shifted", "aligned", "residual", "near", "matched", "shift"]
        metrics = extra+[a+"_gap_"+b for a in readers for b in PARTS]
        ids, blocks = tables.collect(path, predicted, metrics=metrics)
        if by is None:
            by = ids
            y = np.array([label for _, label in ids])
            weights = tables.paired_weights(y)
        if ids != by:
            raise ValueError("Different intervention order")
        main_table = tables.DOC/"benchmark"/info["group"]/(route+".csv")
        reference_ids, prior = tables.collect(main_table, readers, metrics=())
        if ids != reference_ids:
            raise ValueError("Incorrect benchmark order")
        for (rt, method), x in blocks.items():
            tag = dict(route=rt, method=method, n=len(y))
            if not np.allclose(x["matched"], x["shift"], atol=3e-6):
                raise ValueError("Counterfactual energy differs")
            keep = x["unchanged"] == 0
            if np.any(x["aligned"][~keep] != 0) or (route.endswith("pgd") and not keep.all()):
                raise ValueError("Unmatched archived zero edits")
            means.append(dict(**tag, modified=int(keep.sum()), **{k: round(float(x[k].mean()), 6) for k in extra}))
            for reader in readers:
                if not np.array_equal(prior[rt, method][reader], x[reader+"_full"]):
                    raise ValueError("Changed classification")
                checked += len(y)
                out, changes = contrasts(x, reader, y)
                score.append(dict(**tag, reader=reader, **{k: int((v == 100).sum()) for k, v in out.items()},
                                  changed_n=int(keep.sum()),
                                  **{"changed_"+k: int((v[keep] == 100).sum()) for k, v in out.items()}))
                for key, v in changes.items():
                    tags.append(dict(**tag, reader=reader, measure=key))
                    diffs.append(v)
                    vectors[rt, method, reader, key] = v
            if len(tags) >= 128:
                paired.extend(tables.effects(tags, diffs, weights))
                tags, diffs = [], []
    for atk in cross.ATTACKS:
        for method in info["methods"]:
            for measure in changes:
                if measure == "matched_gap":
                    continue
                for source in ("same", "own"):
                    keys = [(("res" if source == "same" else n)+"8_"+atk, method, n, measure) for n in cross.OTHERS]
                    if not all(k in vectors for k in keys):
                        continue
                    tags.append(dict(route=atk, method=method, n=len(y), reader=source+"_external", measure=measure))
                    diffs.append(np.mean([vectors[k] for k in keys], axis=0))
    if tags:
        paired.extend(tables.effects(tags, diffs, weights))
    tables.write(folder/"scores.csv", score)
    tables.write(folder/"means.csv", means)
    tables.write(folder/"paired.csv", paired)
    print("full-image predictions verified", checked)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        main(key)
