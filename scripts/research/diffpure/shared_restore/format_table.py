"""Source-specific change caused only by rounding the published image to eight bits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

import tables
import cross_reader as cross


def main(plan):
    folder = tables.DOC/"format_check"/plan["tag"]
    settings = json.loads((folder/"protocol.json").read_text(encoding="utf-8-sig"))
    info = json.loads((folder/"complete.json").read_text(encoding="utf-8-sig"))
    ids, values = cross.resolve(settings["methods"].keys())
    y = np.array([label for sid, label in ids])
    weights = tables.paired_weights(y)
    output, tags, diffs, rounded, pairs = [], [], [], {}, []
    for rt, checksum in info["hashes"].items():
        path = folder/(rt+".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Invalid image-format record")
        samples, data = tables.collect(path, cross.NAMES, metrics=(*cross.MEASURES, "rounding"))
        if samples != ids:
            raise ValueError("Invalid sample order")
        for (route, method), post in data.items():
            if route != rt:
                raise ValueError("Input source mismatch")
            rounded[rt, method] = post
            pre = values[rt, method]
            for reader in cross.NAMES:
                a, b = [v[reader] == y for v in (post, pre)]
                sign = (a*1.-b*1.)*100
                tag = dict(route=rt, method=method, reader=reader, n=len(y))
                output.append(dict(**tag, continuous=int(b.sum()), quantized=int(a.sum()),
                                   gained=int((a & ~b).sum()), lost=int((~a & b).sum()),
                                   prediction_change=int((pre[reader] != post[reader]).sum()),
                                   rms_rounding=round(post["rounding"].mean(), 6),
                                   ssim=round(post["ssim"].mean(), 7),
                                   rmse=round(post["rmse"].mean(), 6)))
                tags.append(tag)
                diffs.append(sign)
            if len(tags) >= 128:
                pairs.extend(tables.effects(tags, diffs, weights))
                tags, diffs = [], []
    if tags:
        pairs.extend(tables.effects(tags, diffs, weights))
    tables.write(folder/"scores.csv", output)
    tables.write(folder/"paired.csv", pairs)
    tables.write(folder/"overview.csv", cross.combined(rounded, y))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    main(json.loads((tables.DOC.parents[4]/args.plan).read_text(encoding="utf-8-sig")))
