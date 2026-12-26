"""Spatial preservation and texture regeneration controls on current/older R validation inputs."""
import sys
import time
import torch

import study as s
import dev_variants as variants
import diagnostics as val
from advpur.research.diffpure.shared_restore import calibration as ca, regional as reg, guided

DEST = s.DOC/"regional"
ROOT = s.ROOT/"regional"


def proposals(model, head, d):
    x, ref, pair = d["x"], d["v"], d["pair"]
    restored = head(x, d["f"])
    base = ca.iterate(model.classifier, x, restored, ref)
    yield "raw", x
    yield "local", base
    yield "pair", pair
    masks = {
        "none": torch.zeros_like(x), "amplitude": reg.support(base), "early": reg.support(d["u"]),
        "large": reg.support(base, window=21), "narrow": reg.support(base, window=5),
        "broad": reg.support(base, threshold=1.), "observed": reg.support(x),
        "moved": reg.support(base).roll((38, -40), (-2, -1)),
    }
    masks["union"] = 1-(1-masks["amplitude"])*(1-masks["early"])
    for kind, a in masks.items():
        for amount in (.25, .5, 1.):
            yield f"{kind}_{amount}", reg.combine(base, pair, a, amount=amount)
    for band in ("detail", "texture", "smooth"):
        for kind in ("none", "amplitude", "union"):
            z = reg.combine(base, pair, masks[kind], component=band)
            yield f"{kind}_{band}", z
            if kind == "amplitude":
                yield f"{kind}_{band}_correct", guided.corrected(model.classifier, x, z, ref, strength=.6)
    for kind in ("amplitude", "union", "narrow", "broad"):
        z = reg.combine(base, pair, masks[kind])
        flat = guided.match_size(base, pair, z)
        yield f"{kind}_uniform_rms", flat
        yield f"{kind}_ddim", reg.combine(base, d["ddim"], masks[kind])
        yield f"{kind}_correct", guided.corrected(model.classifier, x, z, ref, strength=.6)
        yield f"{kind}_box", guided.box(x, z)


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    test, old = val.previous(spec, device)
    head, key = variants.fit.restored(variants.fit.tag("mixed", "all", variants.fit.SEED), device, identity)
    meta = val.metadata()
    info = dict(inputs=s.json_hash(meta), head=key, old=old,
                code=s.signatures(__file__, val.__file__, reg.__file__, ca.__file__, guided.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, stamp = ROOT/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, stamp):
            images = proposals(model, head, d)
            part = list(val.measure(dict(res=model.classifier, other=test), rt, images, d["x"], y, ids, clean, masks))
            s.save(path, part, stamp)
        output.extend(s.load(path, stamp))
        if rt == "old" and j % 50 == 0:
            print(j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    val.summary(output, DEST)


if __name__ == "__main__":
    main(sys.argv[1])
