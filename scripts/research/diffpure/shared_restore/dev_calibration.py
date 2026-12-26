"""Separate recovery of structure from the small edit needed to make it readable by the guide."""
import sys
import time
import torch

import study as s
import dev_variants as variants
import diagnostics as val
from advpur.research.diffpure.shared_restore import calibration as ca

DEST = s.DOC/"calibration"
ROOT = s.ROOT/"calibration"


def inputs(heads, d):
    x = d["x"]
    return dict(short=d["low8"], low=heads["mixed_low"](x, d["f"]),
                all=heads["mixed_all"](x, d["f"]), semantic=heads["mixed_semantic"](x, d["f"]))


def grid(model, heads, record):
    x, ref = record["x"], record["v"]
    net = model.classifier
    yield "raw", x
    for name, z in inputs(heads, record).items():
        yield name, z
        if name in ("all", "low"):
            for p in (1.5, 2., 2.5, 3.):
                yield f"{name}_x{p}", ca.rescale(x, z, (p,)*3)
                yield f"{name}_sharpen{p}", ca.sharpen(x, z, p)
            for tag, bands in (("slow", (3., 1., 1.)), ("middle", (1., 3., 1.)),
                               ("fast", (1., 1., 3.)), ("upper", (1., 2., 2.)),
                               ("lower", (2., 2., 1.)), ("both", (2., 2., 2.))):
                yield f"{name}_{tag}", ca.rescale(x, z, bands)
                yield f"{name}_{tag}_guard", ca.rescale(x, z, bands, protect=True)
        for rule in ("constant", "confidence", "agreement"):
            yield name+"_"+rule, ca.iterate(net, x, z, ref, rule=rule)
        if name in ("all", "short"):
            for steps in (2, 4, 8, 10):
                yield f"{name}_agree{steps}", ca.iterate(net, x, z, ref, steps=steps)
            yield name+"_unbounded", ca.iterate(net, x, z, ref, steps=10, bound=False)
        if name in ("all", "semantic"):
            for tag, bands in (("flat", (1.5,)*3), ("high", (1., 1.5, 1.5)), ("guard", (2.,)*3)):
                start = ca.rescale(x, z, bands, protect=tag == "guard", bound=True)
                yield name+"_agree_"+tag, ca.iterate(net, x, start, ref)


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    test, old = val.previous(spec, device)
    heads, keys = variants.weights(device, identity)
    meta = val.metadata()
    info = dict(inputs=s.json_hash(meta), heads=keys, old=old,
                code=s.signatures(__file__, val.__file__, variants.__file__, ca.__file__, ca.guided.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, key = ROOT/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, key):
            proposals = grid(model, heads, d)
            part = list(val.measure(dict(res=model.classifier, other=test), rt, proposals, d["x"], y, ids, clean, masks))
            s.save(path, part, key)
        output.extend(s.load(path, key))
        if rt == "old" and j % 50 == 0:
            print(j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    val.summary(output, DEST)


if __name__ == "__main__":
    main(sys.argv[1])
