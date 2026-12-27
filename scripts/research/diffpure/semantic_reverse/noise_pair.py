"""Separate changes due to noise strength, draw averaging, and the final global correction."""
import time

import torch

import cohort as c
from cohort import s, structure, DEVICE
from cross_paths import dec, SEED, SIZE, stage, fit, op, cues

DRAW = 27132
LEVELS = (180, 20)
DEST = c.DOC/"noise"
ROOT = c.ROOT/"noise"


def variations(prior, x, eps, extra, level):
    pos = op.reverse(prior, x, eps, level)
    neg = op.reverse(prior, x, -eps, level)
    independent = op.reverse(prior, x, extra, level)
    return dict(single=pos, anti=.5*(pos+neg), double=.5*(pos+independent)), (neg, independent)


def variance(images, additional, clean):
    y = clean.double()*255
    a = images["single"].double()*255
    mse = lambda z: z.flatten(1).square().mean(1)
    result = {}
    for key, second in zip(("anti", "double"), additional, strict=True):
        b = second.double()*255
        before = .5*(mse(a-y)+mse(b-y))
        cancel = .25*mse(a-b)
        after = mse(images[key].double()*255-y)
        torch.testing.assert_close(before-cancel, after, rtol=2e-6, atol=1e-5)
        result[key] = torch.stack([before, cancel, after], 1).tolist()
    return result


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, model, nets, meta = c.init()
    ids, y, data, field, support = c.archive(spec, meta)
    eta = fit.fields(data["clean"]["x"], stage.REFERENCE_SEED)
    extra = fit.fields(data["clean"]["x"], DRAW)
    index = dec.sample_classes(y, SIZE, SEED)
    meta.update(stage="validation paired trajectory means", seed=SEED, index=index.tolist(), levels=list(LEVELS),
                fields=s.ct.fingerprint([field, eta, extra]), reference_seed=stage.REFERENCE_SEED,
                independent_seed=DRAW, steps=20, endpoint=[10, .6],
                code=s.signatures(__file__, dec.__file__, stage.__file__, c.__file__, fit.__file__, op.__file__))
    s.paths.write_once(DEST/"protocol.json", meta)
    rows, decomposition = [], []
    for j in range(0, len(index), s.BS):
        sl = slice(j, j+s.BS)
        pick = index[sl]
        sid, labels = [ids[i] for i in pick.tolist()], y[pick].to(DEVICE)
        noise, second, independent = (u[pick].to(DEVICE) for u in (field, extra, eta))
        clean = data["clean"]["x"][pick].to(DEVICE)
        area = support[pick].to(DEVICE)
        masks = area, structure.masks(clean, area)
        packed = {}
        for rt, record in data.items():
            x = record["x"][pick].to(DEVICE)
            v = cues.early(model, x, independent)[1]
            outputs = {"raw": x}
            for level in LEVELS:
                images, two = variations(model.purifier, x, noise, second, level)
                if level == 180:
                    torch.testing.assert_close(images["single"], record["ddim"][pick].to(DEVICE), rtol=0, atol=0)
                for name, statistics in variance(images, two, clean).items():
                    for sample, (before, cancelled, after) in zip(sid, statistics, strict=True):
                        decomposition.append(dict(sample=sample, route=rt, level=level, method=name,
                                                  before=before, cancelled=cancelled, after=after))
                for name, z in images.items():
                    outputs[f"{name}_{level}"] = z
                    outputs[f"{name}_{level}_pair"] = model.correct(z, v)
            for name, z in outputs.items():
                rows.extend(c.measure(nets, rt, name, z, x, clean, masks, labels, sid,
                                      predicted=model.classifier.backbone.fc(v).argmax(1)))
            packed[rt] = {k: z.cpu() for k, z in outputs.items()}
        s.save(ROOT/f"{j:04d}.pt", dict(images=packed, ids=sid), [s.json_hash(meta), j])
        print("draws", j+s.BS, round(time.monotonic()-start, 1), flush=True)
    s.write_rows(DEST/"variance.csv", decomposition)
    c.publish(rows, meta, DEST, n=len(index))


if __name__ == "__main__":
    main()
