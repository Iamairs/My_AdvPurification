"""Development-only comparison of older guidance and observation-preserving one-prior alternatives."""
import sys
import time
from collections import defaultdict
import torch

import study as s
import collect_shared as collect
import reference_masks
import baseline
from advpur.research.diffpure.shared_restore import structure, fusion

LEVELS = (8, 16, 24, 32, 48, 64, 96, 128, 180)
ROOT = s.ROOT/"screen"
DEST = s.DOC/"screen"


def alternatives(model, x, eps, source):
    d = source
    ref = (d["vplus"]+d["vminus"])*.5
    score = model.classifier.backbone.fc(ref)
    yield "raw", x
    yield "ddim", d["ddim"]
    yield "pair2", d["pair2"]
    yield "B3", fusion.late(model, x, eps, ref)
    for t in (1, 2, 4):
        yield f"shrink_{t}", fusion.shrink(d["ddim"], d["pair2"], score, t)
    for strength in (.6, 1.5):
        yield f"input_{strength}", fusion.fit_target(model.classifier, x, ref, strength=strength)
    for amount in (.25, .5, .75, .9):
        mixed = (1-amount)*d["ddim"]+amount*x
        detail = fusion.partial_detail(d["ddim"], x, amount)
        yield f"blend_{amount}", mixed
        yield f"blend_{amount}_fit", model.correct(mixed, ref)
        yield f"detail_{amount}", detail
        yield f"detail_{amount}_fit", model.correct(detail, ref)
    # A conditional mean using the same weights, with no second random draw.
    for t in LEVELS:
        z = s.ablation.estimate(model.purifier.process, model.purifier.noise_model, x, eps, 0, t)
        yield f"mean_{t}", z
        yield f"mean_{t}_fit", model.correct(z, ref)
        yield f"mean_{t}_fit15", fusion.fit_target(model.classifier, z, ref, strength=1.5)
    for t in (32, 64, 100):
        def clean(field):
            return s.ablation.estimate(model.purifier.process, model.purifier.noise_model, x, field, t, t)
        z = .5*(clean(eps)+clean(-eps))
        yield f"antithetic_{t}", z
        yield f"antithetic_{t}_fit", model.correct(z, ref)


def summarize(table):
    acc = defaultdict(list)
    for r in table:
        acc[r["route"], r["method"]].append(r)
    scores = []
    for (rt, method), group in acc.items():
        if len(set(r["sample"] for r in group)) != 413 or len(group) != 413:
            raise ValueError(f"Bad development group {rt}, {method}")
        correct = sum(r["label"] == r["res"] for r in group)
        metrics = {k: round(sum(r[k] for r in group)/len(group), 6) for k in group[0]
                   if k not in ("label", "method", "route", "sample", "res")}
        scores.append(dict(route=rt, method=method, n=413, correct=correct, pct=round(100*correct/413, 5), **metrics))
    s.write_rows(DEST/"scores.csv", scores)
    s.write_rows(DEST/"items.csv", table)
    for r in scores:
        if r["route"] == "pgd":
            print(r["method"], r["correct"], r["ssim"], r["stable_rmse"])


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    ids, y, views, field = s.cohort(spec, "val", device)
    mask = reference_masks.get(spec, "val", ids)
    metadata = collect.metadata("val")
    if collect.config(spec, identity, "val", ids, y, field) != metadata:
        raise ValueError("New development observation")
    protocol = dict(input=s.json_hash(metadata), levels=list(LEVELS), verification="development-only",
                    code=s.signatures(__file__, baseline.__file__, structure.__file__, fusion.__file__),
                    support=s.json_hash(reference_masks.tag(spec, "val")))
    s.paths.write_once(DEST/"protocol.json", protocol)
    started, output = time.monotonic(), []
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path, key = ROOT/f"{j:04d}.pt", [s.json_hash(protocol), j]
        if not s.valid(path, key):
            block = collect.batch(metadata, j)
            if block["ids"] != ids[sl] or not torch.equal(y[sl], block["y"]):
                raise ValueError("Different input order")
            clean, support = views["clean"][sl].to(device), mask[sl].to(device)
            masks = support, structure.masks(clean, support)
            records = []
            for route in s.DEV:
                x = views[route][sl].to(device)
                source = {k: v.to(device) for k, v in block["records"][route].items()}
                for method, v in alternatives(model, x, field[sl].to(device), source):
                    metrics = baseline.packed_metrics({"res": model.classifier}, v, y[sl].to(device), clean, x, masks)
                    for i, sid in enumerate(block["ids"]):
                        records.append(dict(sample=sid, label=int(y[j+i]), route=route, method=method,
                                            **{k: row[i] for k, row in metrics.items()}))
            s.save(path, records, key)
        output.extend(s.load(path, key))
        if j % 50 == 0:
            print(j, len(ids), round(time.monotonic()-started, 1), s.gpu_memory(device), flush=True)
    summarize(output)


if __name__ == "__main__":
    main(sys.argv[1])
