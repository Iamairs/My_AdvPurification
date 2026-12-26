"""Confirm the fixed combined estimator on all 413 development pairs, including shuffled reference controls."""
import sys
import time
import torch

import study as s
import dev_variants as var
import diagnostics as val
import foundation as base

DEST = s.DOC/"foundation"
ROOT = s.ROOT/"foundation"


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model = base.Paths(spec, device)
    test, old = val.previous(spec, device)
    meta = val.metadata()
    reference, perm = var.reference_controls(meta)
    info = dict(inputs=s.json_hash(meta), model=base.metadata(), old=old,
                code=s.signatures(__file__, val.__file__, var.__file__), permutation=s.json_hash(perm.tolist()))
    s.paths.write_once(DEST/"protocol.json", info)
    output, start = [], time.monotonic()
    samples, _ = val.data.paired(spec, "val")
    field = val.data.noise(samples, "val", device)
    if s.ct.fingerprint([field]) != val.data.metadata("val")["field"]:
        raise ValueError("Different high-noise observation")
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, stamp = ROOT/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, stamp):
            record = dict(plus=d["u"], minus=d["u"], vplus=d["v"], vminus=d["v"], ddim=d["ddim"], pair2=d["pair"])
            x = d["x"]
            alternatives = model.primary(x, record)
            controls = model.controls(x, record, reference[rt][j:j+s.BS].to(device))
            if tuple(alternatives) != base.MAIN or tuple(controls) != base.CONTROLS:
                raise ValueError("Invalid method list")
            if j == 0:
                eps = field[j:j+s.BS].to(device)
                for name, z in alternatives.items():
                    if name != "raw":
                        torch.testing.assert_close(z, model.deployed(name)(x, eps), atol=0, rtol=0)
                short, _ = model.abbreviated(x, eps)
                for name, z in short.items():
                    torch.testing.assert_close(z, alternatives[name], atol=0, rtol=0)
            images = dict(**alternatives, **controls)
            part = list(val.measure(dict(res=model.model.classifier, other=test), rt, images.items(),
                                    x, y, ids, clean, masks))
            s.save(path, part, stamp)
        output.extend(s.load(path, stamp))
        if rt == "old" and j % 100 == 0:
            print(j, round(time.monotonic()-start, 1), flush=True)
    val.summary(output, DEST)


if __name__ == "__main__":
    main(sys.argv[1])
