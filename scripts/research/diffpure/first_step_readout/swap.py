"""Paired counterfactuals using clean validation chips. These analyses cannot run at deployment."""
import time

import torch
from torch.nn import functional as F

import readouts
import factor_scores
import archives
import factors
from readouts import s, obs, DOC, ROOT, SEEDS
from advpur.research.diffpure import first_step_readout as op

LEVELS = ("lower", "first")
SIGN = {"plus": 1, "minus": -1}
CASES = ("natural", "equal", "reversed")


def load_models(train_data):
    cfg = s.read(DOC/"factor_fit.json")
    if (cfg["observations"] != s.json_hash(s.read(DOC/"factors_complete.json"))
            or cfg["code"]["factor_scores"] != s.sha(factor_scores.__file__)):
        raise ValueError("Check factor fits")
    hashes = {(r["method"], int(r["seed"])): r["state"] for r in s.read_csv(DOC/"factor_training.csv")}
    average = train_data.mean(0)
    scale = (train_data-average).square().mean().sqrt()
    nets = {}
    for name in LEVELS:
        for seed in SEEDS:
            path, key = ROOT/"factor_fit"/f"{name}_{seed}.pt", [s.json_hash(cfg), name, seed]
            saved = s.load(path, key)
            net = readouts.probes.STUDY.emb.Regression(1024)
            net.load_state_dict(saved["model"], strict=True)
            fingerprint = s.ct.fingerprint(list(net.encoder.parameters())+list(net.head.parameters()))
            if hashes[name, seed] != fingerprint:
                raise ValueError("Changed diagnostic fit")
            nets[name, seed] = net.eval().requires_grad_(False)
    return nets, average, scale


def views(ctx, tag):
    dev = ctx["dev"]
    ids = dev["ids"]
    sigma = ctx["meta"][0]["sigma"]
    parts = [obs.batch(ctx["meta"], j, ids[j:j+obs.BATCH]) for j in range(0, len(ids), obs.BATCH)]
    output = {}
    for route in ("clean", "pgd"):
        y = dev[obs.ROUTES[route]] + (SIGN[tag]*ctx["field"])*sigma["100"]
        eps = torch.cat([h[route][tag]["eps"] for h in parts])
        full = torch.cat([h[route][tag]["image"] for h in parts])
        torch.testing.assert_close(full, (y-sigma["180"]*eps).clamp(0, 1), atol=8e-7, rtol=0)
        output[route] = {"lower": (y-sigma["100"]*eps).clamp(0, 1), "first": full}
    return output


def equalize(delta):
    amounts = {name: op.pixel_rms(d) for name, d in delta.items()}
    lower = torch.stack(list(amounts.values())).amin(0)
    if (lower <= 0).any():
        raise ValueError("Empty difference")
    adjusted = {name: d*(lower/amounts[name]).to(d)[:, None, None, None] for name, d in delta.items()}
    for value in adjusted.values():
        torch.testing.assert_close(op.pixel_rms(value), lower, rtol=1e-6, atol=1e-6)
    return adjusted


def matched_views(chips):
    base = chips["clean"]
    diff = {k: chips["pgd"][k]-base[k] for k in LEVELS}
    adjusted = equalize(diff)
    for k in LEVELS:
        for kind in CASES:
            for src in LEVELS:
                change = diff[src] if kind == "natural" else adjusted[src]
                if kind == "reversed":
                    change = -change
                x = base[k]+change
                result = x.clamp(0, 1)
                if kind == "natural" and k == src:
                    torch.testing.assert_close(result, chips["pgd"][src], atol=1e-7, rtol=0)
                    result = chips["pgd"][src]
                yield k, kind, src, result, change, ((x < 0) | (x > 1)).float().mean()


def stress(fit, clean, data):
    """Report unstable training-scale normalization along with bulk and unscaled drift."""
    z = readouts.probes.STUDY.emb.standardize(fit, clean)
    v = readouts.probes.STUDY.emb.standardize(fit, data)
    std = fit.std(0, unbiased=False)
    keep = std >= 1e-5
    mag = (v-z).double().square().sum(1)
    return dict(inactive=int((~keep).sum()), scaled=op.drift(v, z), unscaled=op.drift(data, clean),
                active=op.drift(v[:, keep], z[:, keep]), top_image_share=float(mag.max()/mag.sum()),
                top_channel_share=float((v-z).double().square().sum(0).max()/mag.sum()))


def stress_table(fits):
    return [dict(method=k, **stress(fits["train"]["stats"][:, j], fits["clean"]["stats"][:, j],
                                   fits["pgd"]["stats"][:, j])) for j, k in enumerate(factors.NAMES)]


def joined(ctx, nets, centers, fits, tag, net):
    y = ctx["dev"]["y"]
    images = views(ctx, tag)
    delta = ctx["dev"]["raw_current"]-ctx["dev"]["raw"]
    rows, statistics = [], {}
    offset, scale = centers
    historical = {(r["method"], int(r["seed"])): r for r in s.read_csv(DOC/"factor_by_seed.csv") if r["route"] == "pgd"}
    errors = {k: images["pgd"][k]-images["clean"][k] for k in LEVELS}
    paired_cos = F.cosine_similarity(errors["lower"].flatten(1), errors["first"].flatten(1))
    for base, kind, source, x, change, clipped in matched_views(images):
        summary = torch.cat([factors.noise.summaries(net, b) for b in x.split(obs.BATCH)])
        j = factors.NAMES.index(base)
        inp = readouts.probes.STUDY.emb.standardize(fits["train"]["stats"][:, j], summary)
        outputs = torch.stack([ctx["fc"](nets[base, seed](inp)*scale+offset) for seed in SEEDS])
        valid = outputs.argmax(2) == y
        margin = torch.stack([op.margin(out, y) for out in outputs])
        if base == source and tag == "plus" and kind == "natural":
            torch.testing.assert_close(summary, fits["pgd"]["stats"][:, j], atol=0, rtol=0)
            for i, seed in enumerate(SEEDS):
                if int(valid[i].sum()) != int(historical[base, seed]["hits"]):
                    raise ValueError("Changed score on original pair")
        result = valid.double().mean(0)
        statistics[base, kind, source] = result.numpy()*100
        out_delta = x-images["clean"][base]
        rows.append(dict(field=tag, base=base, mode=kind, source=source, n=len(y),
                         hits=[int(v) for v in valid.sum(1)], pct=round(float(result.mean())*100, 6),
                         margin=round(float(margin.mean()), 6),
                         rms=round(float(op.pixel_rms(change).mean()), 6),
                         clipped=round(float(clipped), 9),
                         rms_after=round(float(op.pixel_rms(out_delta).mean()), 6),
                         projection=round(float(op.response_change(out_delta, delta).mean()), 6),
                         input_cos=round(float(F.cosine_similarity(delta.flatten(1), out_delta.flatten(1)).mean()), 6),
                         paired_cos=round(float(paired_cos.mean()), 6)))
        print(tag, base, kind, source, rows[-1]["pct"], flush=True)
    return rows, statistics


@torch.no_grad()
def main():
    start = time.monotonic()
    ctx = readouts.context()
    fits, train, _ = factor_scores.inputs(ctx)
    nets, offset, scale = load_models(train)
    net = s.paths.classifier(ctx["spec"], "cpu").eval().requires_grad_(False)
    cfg = dict(stage="development post hoc clean paired cross-over", n=len(ctx["dev"]["ids"]),
               sources=s.json_hash(s.read(DOC/"factor_fit.json")), signs=SIGN, levels=list(LEVELS),
               pairs=list(CASES), seed=archives.SEED, repeats=5000, code=s.signatures(__file__, op.__file__))
    s.paths.write_once(DOC/"swap.json", cfg)
    index = archives.draws(ctx["dev"]["y"].numpy())
    rows, tests = [], []
    for tag in SIGN:
        records, p = joined(ctx, nets, (offset, scale), fits, tag, net)
        rows.extend(records)
        for k in LEVELS:
            for mode in CASES:
                for kind, a, b in (("fix_base", p[k, mode, "first"], p[k, mode, "lower"]),
                                   ("fix_source", p["first", mode, k], p["lower", mode, k])):
                    tests.append(dict(field=tag, mode=mode, contrast=kind, fixed=k, **archives.diff(a, b, index)))
            for source in LEVELS:
                tests.append(dict(field=tag, mode="reversed_minus_equal", contrast="flip_"+source, fixed=k,
                                  **archives.diff(p[k, "reversed", source], p[k, "equal", source], index)))
        print("elapsed", round(time.monotonic()-start, 1))
    s.write_rows(DOC/"swap.csv", rows)
    s.write_rows(DOC/"swap_paired.csv", tests)
    s.write_rows(DOC/"feature_scale.csv", stress_table(fits))


if __name__ == "__main__":
    main()
