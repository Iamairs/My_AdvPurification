"""Spectral audit on the validation examples. Use orthogonal DCT bands for additive error energy."""
import math
import sys
import time

import torch

import study as s
import dev_variants as var
import diagnostics as val
from advpur.research.diffpure.shared_restore import guided, calibration as ca

DEST = s.DOC/"bands"
FREQ = (0, 1, 8, 16, 32, 64, 128, 200)


def transform(z):
    if z.shape[-2:] != (128, 128):
        raise ValueError("This audit uses 128-sample axes")
    x = torch.arange(128, dtype=z.dtype, device=z.device)
    mat = torch.cos((math.pi/128)*x[:, None]*(x+.5)[None, :])/8
    mat[0] /= math.sqrt(2)
    return (mat@z)@mat.T


def bands(device):
    x = torch.arange(128, device=device).square()
    f2 = x[:, None]+x[None, :]
    return [((f2 >= a*a) & (f2 < b*b)).flatten() for a, b in zip(FREQ, FREQ[1:])]


def projections(x, e, y, masks):
    change, observed, target = transform(torch.cat([y-x, x, e], dim=0).double()).flatten(1).chunk(3)
    scale = 255**2/(128*128)
    components = []
    for m in masks:
        u, v, t = change[:, m], observed[:, m], target[:, m]
        components.append(torch.stack([u.square().sum(1), v.square().sum(1), t.square().sum(1),
                                       (u*t).sum(1), (v*t).sum(1), (u-t).square().sum(1)], dim=1))
    out = torch.stack(components, dim=1)*scale
    torch.testing.assert_close(out[:, :, 0].sum(1), (y-x).double().square().flatten(1).mean(1)*255**2)
    return out


@torch.no_grad()
def main(device):
    meta = val.metadata()
    spec = s.setup(device)
    model = s.paths.classifier(spec, device)
    identity = s.read(s.DOC/"shared_val.json")["model"]
    head, checkpoint = var.fit.restored(var.fit.tag("mixed", "all", var.fit.SEED), device, identity)
    masks = bands(device)
    config = dict(input=s.json_hash(meta), checkpoint=checkpoint, frequencies=list(FREQ), device=device,
                  code=s.signatures(__file__, ca.__file__, guided.__file__, val.__file__))
    s.paths.write_once(DEST/"protocol.json", config)
    sums, numbers = {}, {}
    start = time.monotonic()
    for j, rt, d, ids, y, clean, _ in val.groups(meta, spec, device):
        if rt == "clean":
            continue
        x, v = d["x"], d["v"]
        base = head(x, d["f"])
        images = dict(pair=d["pair"], ddim=d["ddim"], low8=d["low8"], spatial=base,
                      short=guided.corrected(model, x, d["low8"], v), agree=ca.iterate(model, x, base, v))
        for name, image in images.items():
            t = projections(x, clean-x, image, masks)
            sums[rt, name] = sums.get((rt, name), 0)+t.sum(0)
            numbers[rt, name] = numbers.get((rt, name), 0)+len(t)
        if j % 100 == 0:
            print(j, rt, round(time.monotonic()-start, 1), flush=True)
    stats = []
    for (rt, name), total in sums.items():
        n = numbers[rt, name]
        if n != 413:
            raise ValueError("Unpaired bands")
        for a, b, values in zip(FREQ, FREQ[1:], total.tolist()):
            d, x, e, de, xe, err = (v/n for v in values)
            stats.append(dict(route=rt, method=name, start=a, end=b, change=d, observed=x, error=e, after=err,
                              cosine=de/math.sqrt(d*e), input_cos=xe/math.sqrt(x*e), oracle_gain=de/d,
                              removed=de/e, delta_mse=err-e))
    s.write_rows(DEST/"scores.csv", stats)


if __name__ == "__main__":
    main(sys.argv[1])
