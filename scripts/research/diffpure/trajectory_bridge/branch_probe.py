"""Development-only diagnostic of antithetic averaging. No retraining or model selection."""
from __future__ import annotations

import argparse
import gc
import time

import torch

import experiment as ex
from experiment import s, DEVICE, BATCH, DOC, TEMP, path
import train_bridge as fit
import score
from advpur.research.diffpure.shared_restore import structure

SCALE = (0., .25, .5, .75, 1.)
TAGS = ("prior_120", "bridge75_120", "roll75_120", "roll75_20", "roll75_40")


def paired_outputs(board, x, field, runner):
    z = torch.cat((board.start(x, field), board.start(x, -field)))
    for k, t in enumerate(board.grid):
        eps = runner(z, path.clock(z, t))
        z = board.advance(z, eps, k)[0]
    return ((z+1)*.5).clamp(0, 1).chunk(2)


def detail(z):
    return z-structure.mean_map(z, 5)


def mixture(positive, negative, ratio):
    mean = (positive+negative)*.5
    if not 0 <= ratio <= 1:
        raise ValueError("Expected a convex mixture")
    if ratio == 1:
        return positive, negative
    return mean+ratio*(positive-mean), mean+ratio*(negative-mean)


def stats(nets, clean, p, q, scale):
    x, y = mixture(p, q, scale)
    images = torch.cat([x, y])
    orig = torch.cat([clean, clean])
    rms = structure.spread
    metrics = dict(rmse=rms(images-orig), detail=rms(detail(images)), clean_detail=rms(detail(orig)),
                   ssim=structure.im.structural_similarity(images, orig))
    for name, net in nets.items():
        a, b = [net(u) for u in (x, y)]
        metrics[name] = torch.cat((a, b)).argmax(1)
        metrics[name+"_avg_logits"] = ((a+b)*.5).argmax(1).repeat(2)
    return metrics


def inputs(spec, cpu):
    if cpu:
        data, _ = ex.data.paired(spec, "val")
        pos = ex.semantic.calibration_indices(data["ids"], data["y"].tolist())[1]
        return dict(ids=[data["ids"][i] for i in pos], y=data["y"][pos],
                    views={rt: data[name][pos] for rt, name in zip(
                        ex.DEV, ("raw", "raw_current", "raw_old"), strict=True)})
    full = ex.validation(spec)
    return ex.subset(full, full["val"])


def load(tag, rt, j):
    stamp = s.read(DOC/"generated"/tag/"dev"/rt/"plain.json")
    hashes = stamp.pop("sha256")
    stamp.pop("output")
    f = TEMP/"generated"/tag/"dev"/rt/"plain"/f"{j:04d}.pt"
    if s.sha(f) != hashes[j//BATCH]:
        raise ValueError("Stale branch input")
    return s.load(f, [s.json_hash(stamp), j])


@torch.no_grad()
def check(spec, pack, nets, tag, rt, cpu):
    device = "cpu" if cpu else DEVICE
    group, level = tag.rsplit("_", 1)
    shared, identity = s.model(spec, device)
    digest = fit.load(shared, identity, group, int(level))
    board = path.Schedule(shared.purifier.process, int(level))
    runner = None if cpu else ex.make_runner(shared.purifier.model, 2*BATCH)
    out = DOC/("branches_preview" if cpu else "branches")/tag/rt
    rows = []
    maximum = 0.
    begin = time.monotonic()
    for j in range(0, len(pack["ids"]), BATCH):
        sl = slice(j, j+BATCH)
        clean = pack["views"]["clean"][sl].to(device)
        x = pack["views"][rt][sl].to(device)
        saved = load(tag, rt, j)
        if cpu:
            state = saved["positive19"]
            eps = shared.purifier.model(state, path.clock(state, board.grid[-1]))[:, :1]
            pos = ((board.advance(state, eps, 19)[0]+1)*.5).clamp(0, 1)
            neg = (2*saved["image"]-pos).clamp(0, 1)
        else:
            field = pack["field"][sl].to(device)
            pos, neg = paired_outputs(board, x, field, runner)
        # CPU re-estimation of the positive final step can differ at saturation.
        # Bound this preview discrepancy below 0.01 display units. GPU replay must be exact.
        atol = .01/255 if cpu else 0
        maximum = max(maximum, float(((pos+neg)*.5-saved["image"].to(device)).abs().max()))
        torch.testing.assert_close((pos+neg)*.5, saved["image"].to(device), rtol=0, atol=atol)
        for w in SCALE:
            metrics = stats(nets, clean, pos, neg, w)
            columns = {k: v.tolist() for k, v in metrics.items()}
            for i, sid in enumerate(pack["ids"][sl]):
                for sign, index in (("plus", i), ("minus", i+len(x))):
                    item = {k: round(v[index], 8) for k, v in columns.items()}
                    rows.append(dict(sample=sid, label=int(pack["y"][j+i]), weight=w, sign=sign, **item))
    score.save_table(out/"items.csv.gz", rows)
    summary = []
    for weight in SCALE:
        for sign in ("plus", "minus"):
            r = [m for m in rows if m["weight"] == weight and m["sign"] == sign]
            n = len(r)
            counts = {k: sum(z[k] == z["label"] for z in r) for name in nets for k in (name, name+"_avg_logits")}
            means = {k: round(sum(z[k] for z in r)/n, 6) for k in ("rmse", "ssim", "detail", "clean_detail")}
            summary.append(dict(model=tag, route=rt, weight=weight, sign=sign, n=n, **counts, **means,
                                predicts_class8=sum(z["other"] == 8 for z in r)))
    s.write_rows(out/"summary.csv", summary)
    s.paths.write_once(out/"protocol.json", dict(code=s.sha(__file__), n=len(pack["ids"]), weights=digest,
                     model=tag, route=rt, cpu_reconstructed_negative=cpu, max_tolerance=atol,
                     max_mean_error=maximum, scales=list(SCALE),
                     inputs=s.sha(DOC/"generated"/tag/"dev"/rt/"plain.json"), data=s.sha(out/"items.csv.gz")))
    print(tag, rt, "seconds", round(time.monotonic()-begin, 2), summary[0], summary[-2], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tags", nargs="+", choices=TAGS, default=list(TAGS))
    p.add_argument("--routes", nargs="+", choices=ex.DEV, default=list(ex.DEV))
    p.add_argument("--cpu-preview", action="store_true")
    args = p.parse_args()
    spec = s.setup("cpu") if args.cpu_preview else ex.setup()
    device = "cpu" if args.cpu_preview else DEVICE
    selected = inputs(spec, args.cpu_preview)
    if selected["ids"] != s.read(DOC/"splits/dev.json")["samples"]:
        raise ValueError("Unpaired development originals")
    readers = dict(res=s.paths.classifier(spec, device), other=ex.diagnostics.previous(spec, device)[0],
                   mob=ex.panels.network(spec, "mob", device))
    for model in readers.values():
        model.eval().requires_grad_(False)
    for name in args.tags:
        for source in args.routes:
            check(spec, selected, readers, name, source, args.cpu_preview)
            gc.collect()
