"""Separate vector readability, teacher feature reconstruction and actual image correction on train and val."""
import argparse
import time

import torch
from torch.nn import functional as F

import study as s
import train_joint as train
import diagnostics as val
import generate_joint
from advpur.research.diffpure.shared_restore import structure

DEST = s.DOC/"fit_gap"
ROOT = s.ROOT/"fit_gap"


def measure(net, previous, x, z, clean, labels, ref, low):
    a, b = [s.tr.responses(net, v)[1] for v in (clean, z)]
    head = net.backbone.fc
    expected = head(a)
    out = head(b)
    scores = dict(input=net(x), clean=expected, image=out,
                  old_input=previous(x), old_clean=previous(clean), old_image=previous(z))
    features = dict(image_vec=b)
    if ref is not None:
        features.update(early_vec=ref, low_vec=low)
        scores.update(early=head(ref), own=head(low))
    metrics = {k: v.argmax(1) for k, v in scores.items()}
    for k, v in features.items():
        metrics[k] = F.cosine_similarity(a, v, dim=1)
    for k in ("image", "old_image"):
        v = scores[k]
        other = v.masked_fill(F.one_hot(labels, 10).bool(), -torch.inf).amax(1)
        metrics[k+"_gap"] = v.gather(1, labels[:, None])[:, 0]-other
    return dict(**metrics, rmse=structure.spread(z-clean), input_rmse=structure.spread(x-clean),
                displacement=structure.spread(z-x))


def report(rows, n, route):
    if len({r["sample"] for r in rows}) != n or len(rows) != n:
        raise ValueError("Unmatched cohort")
    metrics = {}
    for key in rows[0]:
        if key in ("sample", "label"):
            continue
        if key in ("early", "own", "input", "clean", "image", "old_input", "old_clean", "old_image"):
            hits = sum(r[key] == r["label"] for r in rows)
            metrics[key] = hits
            metrics[key+"_pct"] = round(100*hits/n, 5)
        else:
            metrics[key] = round(sum(float(r[key]) for r in rows)/n, 7)
    return dict(route=route, n=n, **metrics)


@torch.no_grad()
def main(spec, base, device, split):
    pack, src = train.data.paired(spec, split)
    model, identity = train.load_net(spec, base, device)
    mode = "pair" if model.feedback else "off"
    gen = generate_joint.Generator(model, {"main": dict(source=mode)}, device)
    net = s.paths.classifier(spec, device)
    previous, old = val.previous(spec, device)
    field = train.data.noise(pack, split, device)
    n = len(field)
    if s.ct.fingerprint([field]) != train.data.metadata(split)["field"]:
        raise ValueError("Incorrect high-time observation")
    dest = DEST/base/split
    meta = dict(parent=identity, old=old, source=src, n=n, split=split, ids=s.json_hash(pack["ids"]),
                field=s.ct.fingerprint([field]), code=s.signatures(__file__, generate_joint.__file__, val.__file__))
    s.paths.write_once(dest/"protocol.json", meta)
    start, summary = time.monotonic(), []
    for rt, name in zip(val.ROUTES, ("raw", "raw_current", "raw_old")):
        path, key = ROOT/base/split/(rt+".pt"), [s.json_hash(meta), rt]
        if not s.valid(path, key):
            rows = []
            for j in range(0, n, s.BS):
                sl = slice(j, j+s.BS)
                clean, x, y = [pack[k][sl].to(device) for k in ("raw", name, "y")]
                images, vectors = gen(x, field[sl].to(device))
                hi, lo = (vectors[k].to(device) if k in vectors else None for k in ("pair", "low"))
                part = measure(net, previous, x, images["main"], clean, y, hi, lo)
                if not all(torch.isfinite(v).all() for v in part.values()):
                    raise ValueError("Invalid feature diagnostic")
                columns = {k: v.tolist() for k, v in part.items()}
                labels = y.tolist()
                rows.extend(dict(sample=sid, label=labels[i], **{k: v[i] for k, v in columns.items()})
                            for i, sid in enumerate(pack["ids"][sl]))
            s.save(path, rows, key)
        rows = s.load(path, key)
        if [r["sample"] for r in rows] != pack["ids"]:
            raise ValueError("Wrong order of samples")
        summary.append(report(rows, n, rt))
        s.write_rows(dest/(rt+".csv"), rows)
        print(base, split, rt, summary[-1]["image"], summary[-1]["old_image"], round(time.monotonic()-start, 1))
    s.write_rows(dest/"scores.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    settings = s.setup(args.device)
    for name in args.models:
        for split in ("val", "train"):
            main(settings, name, args.device, split)
