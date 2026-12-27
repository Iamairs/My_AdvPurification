"""Identify the contribution of the actual instance to the old DDIM endpoint correction."""
import time
import torch

import cohort as c
from cohort import s, replacement, structure, DEVICE


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, model, nets, meta = c.init()
    ids, y, data, field, support = c.archive(spec, meta)
    indices = {f"within{i+1}": replacement.permutation(y, "within", seed) for i, seed in enumerate(c.SEEDS)}
    indices["between"] = replacement.permutation(y, "between", c.SEEDS[0])
    meta.update(stage="endpoint-only validation diagnosis", seeds=list(c.SEEDS), steps=10, strength=.6,
                permutations={k: s.json_hash(v.tolist()) for k, v in indices.items()},
                code=s.signatures(__file__, c.__file__, structure.__file__, replacement.__file__, s.layer_guidance.__file__))
    rows, fc = [], model.classifier.backbone.fc
    for j in range(0, len(y), s.BS):
        sl = slice(j, j+s.BS)
        clean = data["clean"]["x"][sl].to(DEVICE)
        target = y[sl].to(DEVICE)
        area = support[sl].to(DEVICE)
        masks = area, structure.masks(clean, area)
        ideal = s.tr.responses(model.classifier, clean)[1]
        for rt, record in data.items():
            x, base, own = (record[k][sl].to(DEVICE) for k in ("x", "ddim", "v"))
            if j == 0 or j+s.BS >= len(ids):
                eps = field[sl].to(DEVICE)
                torch.testing.assert_close(base, model.generate(x, eps), rtol=0, atol=0)
                v = .5*(model.observe(x, eps)[1]+model.observe(x, -eps)[1])
                torch.testing.assert_close(own, v, rtol=0, atol=0)
            hints = {"own": own, **{k: record["v"][idx[sl]].to(DEVICE) for k, idx in indices.items()}, "ideal": ideal}
            for method in ("raw", "ddim", *hints):
                hint = hints.get(method, own)
                if method in hints:
                    out = model.correct(base, hint)
                else:
                    out = x if method == "raw" else base
                if method == "own":
                    torch.testing.assert_close(out, record["pair"][sl].to(DEVICE), atol=0, rtol=0)
                rows.extend(c.measure(nets, rt, method, out, x, clean, masks, target, ids[sl],
                                      predicted=fc(hint).argmax(1), from_ddim=structure.spread(out-base)))
        if j % 100 == 0:
            print("swaps", j, round(time.monotonic()-start, 1), flush=True)
    c.publish(rows, meta, c.DOC/"endpoint")


if __name__ == "__main__":
    main()
