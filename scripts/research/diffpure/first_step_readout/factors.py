"""Paired CPU observations at fixed time 180. Only train and validation chips are allowed."""
import time

import torch

import noise_control as noise
import observe as obs
from observe import s, ROOT, DOC

SAMPLE = 28131
DRAW = 28132
EACH = 50
LEVELS = (0, 100, 180)
NAMES = ("input", "gaussian", "lower", "first", "known", "shifted", "no_noise", "higher")


def choose(labels):
    rng = torch.Generator().manual_seed(SAMPLE)
    sets = []
    for label in range(10):
        group = (labels == label).nonzero(as_tuple=True)[0]
        if len(group) < EACH:
            raise ValueError("Not enough training images")
        sets.append(group[torch.randperm(len(group), generator=rng)[:EACH]])
    return torch.cat(sets).sort().values


def training(spec, source):
    pack, _ = obs.c.val.data.paired(spec, "train")
    idx = choose(source["y"])
    if pack["ids"] != source["ids"] or not torch.equal(pack["y"], source["y"]):
        raise ValueError("Missing or reordered clean images")
    x = pack["raw"][idx]
    return idx, x, torch.randn(x.shape, generator=torch.Generator().manual_seed(DRAW))


def protocol(meta, source, field):
    idx = choose(source["y"])
    return dict(stage="controlled development observations", split=["train", "val"], each=EACH,
                subset=SAMPLE, ids=s.json_hash([source["ids"][i] for i in idx.tolist()]),
                draw=DRAW, training_noise=s.ct.fingerprint([field]), levels=list(LEVELS),
                condition=180, transforms=list(NAMES), batch=obs.BATCH, registered=s.json_hash(meta[0]),
                code=s.signatures(__file__, obs.__file__, s.ablation.__file__, s.tr.__file__, noise.__file__))


def transforms(x, e, outputs, sigma):
    """Match the subtraction norm before clipping for the last two direction controls."""
    y = x+sigma["100"]*e
    estimated = outputs[100]["eps"]
    length = lambda t: torch.linalg.vector_norm(t, dim=(1, 2, 3), keepdim=True)
    known = e*(length(estimated)/length(e).clamp_min(1e-8))
    rolled = estimated.roll((64, 64), (2, 3))
    for other in (known, rolled):
        torch.testing.assert_close(length(estimated), length(other), rtol=2e-5, atol=1e-5)
    def minus(t, u):
        return (y-sigma[str(t)]*u).clamp(0, 1)
    torch.testing.assert_close(minus(180, estimated), outputs[100]["image"], atol=8e-7, rtol=0)
    return dict(input=x, gaussian=y.clamp(0, 1), lower=minus(100, estimated), first=outputs[100]["image"],
                known=minus(180, known), shifted=minus(180, rolled),
                no_noise=outputs[0]["image"], higher=outputs[180]["image"])


def extract(model, x, e, existing):
    estimates = {}
    for q in LEVELS:
        if q == 100 and existing is not None:
            estimates[q] = existing
            continue
        model.actual = q
        estimates[q] = obs.run_one(model, x, e, False)
    model.actual = 100
    return estimates


def chunks(cfg, split, j):
    return ROOT/"factors"/split/f"{j:04d}.pt", [s.json_hash(cfg), split, j]


def load(cfg, case, n):
    batches = [s.load(*chunks(cfg, case, j)) for j in range(0, n, obs.BATCH)]
    return {key: torch.cat([z[key] for z in batches]) for key in ("stats", "error", "difference", "clipped")}


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, dev, eps, parent = obs.setup()
    source = noise.probe.source(spec)
    _, x, e = training(spec, source)
    meta = obs.metadata()
    cfg = protocol(meta, source, e)
    s.paths.write_once(DOC/"factors.json", cfg)
    model, identity = s.model(spec, "cpu")
    if identity != parent["validation"]["model"] or identity != meta[0]["model"]:
        raise ValueError("Different denoiser")
    for group, base, field in (("train", x, e), ("val", dev["raw"], eps)):
        names = {"train": base} if group == "train" else {"clean": base, "pgd": dev["raw_current"]}
        for j in range(0, len(base), obs.BATCH):
            if all(s.valid(*chunks(cfg, k, j)) for k in names):
                continue
            sl = slice(j, j+obs.BATCH)
            ref = obs.batch(meta, j, dev["ids"][sl]) if group == "val" else None
            clean = None
            for case, images in names.items():
                sample = images[sl]
                estim = extract(model, sample, field[sl], None if ref is None else ref[case]["plus"])
                views = transforms(sample, field[sl], estim, meta[0]["sigma"])
                if tuple(views) != NAMES:
                    raise ValueError("Unexpected factors")
                stack = torch.stack(list(views.values()), 1)
                if clean is None:
                    clean = stack
                features = torch.stack([noise.summaries(model.classifier, v) for v in views.values()], 1)
                rms = lambda t: 255*t.flatten(2).square().mean(2).sqrt()
                output = dict(stats=features, error=rms(stack-base[sl, None]), difference=rms(stack-clean),
                              clipped=((stack == 0) | (stack == 1)).float().flatten(2).mean(2))
                path, key = chunks(cfg, case, j)
                s.save(path, output, key)
            if j % 50 == 0 or j+obs.BATCH >= len(base):
                print(group, min(j+obs.BATCH, len(base)), "seconds", round(time.monotonic()-start, 1), flush=True)
    hashes = {}
    for name in ("train", "clean", "pgd"):
        pack = load(cfg, name, len(x) if name == "train" else len(eps))
        hashes[name] = s.ct.fingerprint(list(pack.values()))
    s.paths.write_once(DOC/"factors_complete.json", dict(protocol=s.json_hash(cfg), arrays=hashes))


if __name__ == "__main__":
    main()
