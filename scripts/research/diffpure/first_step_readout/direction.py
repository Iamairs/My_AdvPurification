"""Paired error components on a fixed clean base; this diagnostic uses unavailable clean targets."""
import torch
from torch.nn import functional as F

import swap
from swap import s, obs, factors, factor_scores, readouts, op, DOC, SEEDS, archives


def decompose(h, delta):
    if h.shape != delta.shape or h.ndim != 4 or (op.pixel_rms(delta) == 0).any():
        raise ValueError("A nonempty paired input difference is required")
    along = op.response_change(h, delta)[:, None, None, None].to(delta)*delta
    rest = h-along
    torch.testing.assert_close(op.response_change(rest, delta), torch.zeros(len(h), dtype=torch.double),
                               atol=5e-7, rtol=0)
    return dict(both=h, parallel=along, orthogonal=rest, reverse_parallel=rest-along)


def prior_case(ctx):
    """Same field, same current classifier and fitted readers, change only the source of the fixed input."""
    ids = ctx["dev"]["ids"]
    q = ctx["meta"][0]["sigma"]
    parts = [obs.batch(ctx["meta"], j, ids[j:j+obs.BATCH])["old"]["plus"]
             for j in range(0, len(ids), obs.BATCH)]
    img, eps = [torch.cat([p[k] for p in parts]) for k in ("image", "eps")]
    y = ctx["dev"]["raw_old"]+ctx["field"]*q["100"]
    torch.testing.assert_close((y-q["180"]*eps).clamp(0, 1), img, atol=8e-7, rtol=0)
    return dict(lower=(y-q["100"]*eps).clamp(0, 1), first=img)


def score(net, fitted, x, scale, center, readers, fc, y):
    raw = torch.cat([factors.noise.summaries(net, b) for b in x.split(obs.BATCH)])
    z = readouts.probes.STUDY.emb.standardize(fitted, raw)
    scores = [fc(r(z)*scale+center) for r in readers]
    hit = torch.stack([p.argmax(1) == y for p in scores])
    margin = torch.stack([op.margin(p, y) for p in scores])
    return hit, margin


@torch.no_grad()
def main():
    ctx = readouts.context()
    fits, train, _ = factor_scores.inputs(ctx)
    nets, center, scale = swap.load_models(train)
    net = s.paths.classifier(ctx["spec"], "cpu").eval().requires_grad_(False)
    y = ctx["dev"]["y"]
    pictures = swap.views(ctx, "plus")
    pictures["old"] = prior_case(ctx)
    cases = s.read_csv(DOC/"swap.csv")
    stored = {(r["base"], r["source"]): r for r in cases if r["mode"] == "natural" and r["field"] == "plus"}
    index = archives.draws(y.numpy())
    rows, comparisons = [], []
    for case in ("pgd", "old"):
        delta = ctx["dev"][obs.ROUTES[case]]-ctx["dev"]["raw"]
        for base in swap.LEVELS:
            readers = [nets[base, seed] for seed in SEEDS]
            u = pictures["clean"][base]
            v = pictures[case][base]
            h = v-u
            hits = {}
            for name, response in decompose(h, delta).items():
                x = v if name == "both" else (u+response).clamp(0, 1)
                j = factors.NAMES.index(base)
                pred, margin = score(net, fits["train"]["stats"][:, j], x, scale, center, readers, ctx["fc"], y)
                mean = lambda t: round(float(t.double().mean()), 6)
                hits[name] = pred.double().mean(0).numpy()*100
                if case == "pgd" and name == "both" and abs(hits[name].mean()-float(stored[base, base]["pct"])) > 1e-5:
                    raise ValueError("Failed to reproduce baseline")
                rows.append(dict(route=case, base=base, kind=name, n=len(y), hits=pred.sum(1).tolist(),
                                 pct=round(float(hits[name].mean()), 6), margin=mean(margin),
                                 before=mean(op.pixel_rms(response)), after=mean(op.pixel_rms(x-u)),
                                 projection=mean(op.response_change(x-u, delta)),
                                 input_cos=mean(F.cosine_similarity((x-u).flatten(1), delta.flatten(1))),
                                 clipped=mean((u+response < 0) | (u+response > 1))))
                print(case, base, name, rows[-1]["pct"], flush=True)
            for k in ("parallel", "orthogonal", "reverse_parallel"):
                comparisons.append(dict(route=case, base=base, variant=k, baseline="both",
                                        **archives.diff(hits[k], hits["both"], index)))
    s.write_rows(DOC/"direction.csv", rows)
    s.write_rows(DOC/"direction_paired.csv", comparisons)
    s.paths.write_once(DOC/"direction.json", dict(stage="development post hoc paired projection",
                       parent=s.json_hash(s.read(DOC/"swap.json")), seed=archives.SEED, repetitions=5000,
                       code=s.signatures(__file__, swap.__file__, op.__file__)))


if __name__ == "__main__":
    main()
