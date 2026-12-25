"""Pair each new image with the same DDIM base and number of native observations."""
from collections import defaultdict

import numpy as np

from common import json_hash, read, read_csv, sha, write_rows
import capacity_endpoint as run
from pair_endpoints_report import METRICS, READERS, groups
from paired_readouts import draws, paired


def archive():
    protocol = read(run.DEST/"protocol.json")
    if (protocol["previous"] != json_hash(read(run.original.DEST/"protocol.json"))
            or protocol["script"] != sha(run.__file__) or protocol["identity"]["model"] != run.MODEL
            or protocol["identity"]["reader"] != run.READER or protocol["methods"] != list(run.MODES)
            or protocol["code"] != sha(run.separate_observation.__file__)):
        raise ValueError("Unexpected validation protocol")
    data = defaultdict(list)
    for r in read_csv(run.DEST/"items.csv"):
        data[r["route"], r["method"]].append(r)
    if set(data) != {(k, m) for k in run.local.ROUTES for m in run.MODES}:
        raise ValueError("Missing or unexpected methods")
    for split, route, previous, y in groups():
        updated = {}
        for mode in run.MODES:
            block = [r for r in data[route, mode] if split == "full" or r["outside"] == "1"]
            if json_hash([r["sample"] for r in block]) != protocol["split" if split == "full" else "outside"]:
                raise ValueError("Unexpected sample ordering")
            values = {k: np.array([float(r[k]) for r in block]) for k in (*READERS, *METRICS, "label")}
            if (not np.array_equal(values["label"], y) or not all(np.isfinite(v).all() for v in values.values())
                    or not all(np.isin(values[k], np.arange(10)).all() for k in READERS)):
                raise ValueError("Non-finite measurements or mismatched labels")
            updated[mode] = values
        yield split, route, previous, updated, y


def main():
    scores, comparisons, fidelity, errors, changes, joint = [], [], [], [], [], []
    for split, route, prior, present, y in archive():
        ix = draws(y, n=5000)
        for method, v in present.items():
            tag = dict(split=split, route=route, method=method)
            fidelity.append(dict(**tag, n=len(y), **{k: round(float(v[k].mean()), 7) for k in METRICS}))
            r, m = (v[k] == y for k in ("resnet", "mobile"))
            joint.append(dict(**tag, n=len(y), both=int((r & m).sum()), only_resnet=int((r & ~m).sum()),
                              only_mobile=int((~r & m).sum()), neither=int((~r & ~m).sum())))
            for reader in READERS:
                head = dict(**tag, reader=reader)
                target = v[reader] == y
                scores.append(dict(**head, n=len(y), correct=int(target.sum()), pct=round(100*float(target.mean()), 5)))
                alternatives = {"native_"+method: prior[method][reader] == y}
                if method == "pair2":
                    alternatives["single"] = present["single"][reader] == y
                if reader in ("resnet", "mobile"):
                    png = v["png_"+reader]
                    changes.append(dict(**head, switches=int((png != v[reader]).sum()), **paired(png == y, target, ix)))
                    ref = v["reference"] == y
                    raw = prior["raw"][reader] == y
                    alternatives.update(reference=ref, raw=raw, ddim=prior["ddim"][reader] == y)
                    for status, mask in (("hit", ref), ("miss", ~ref)):
                        errors.append(dict(**head, reference=status, n=int(mask.sum()), correct=int((target & mask).sum()),
                                           rescued=int((target & ~raw & mask).sum()),
                                           lost=int((~target & raw & mask).sum()),
                                           follows=int(((v[reader] == v["reference"]) & mask).sum())))
                for baseline, base in alternatives.items():
                    comparisons.append(dict(**head, baseline=baseline, **paired(target, base, ix)))
            print(split, route, method, int((v["reference"] == y).sum()), int(r.sum()), int(m.sum()), flush=True)
    for name, result in (("scores", scores), ("paired", comparisons), ("fidelity", fidelity),
                         ("reference", errors), ("quantization", changes), ("joint", joint)):
        write_rows(run.DEST/(name+".csv"), result)


if __name__ == "__main__":
    main()
