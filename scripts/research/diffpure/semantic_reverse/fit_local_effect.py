"""Clean-only closed-form calibration. Never fine-tune the prior or a classifier."""
import argparse
import time

import torch

import cohort as c
from cohort import s, DEVICE
from advpur.research.diffpure.semantic_reverse import conditional as op
from advpur.research.diffpure.shared_restore import cues

TRAIN_N = 160
RIDGE = 1e-6
SEED = 27111
SOURCES = ("early", "blur")


def fields(x, seed):
    return torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))


def file(level):
    return c.ROOT/f"calibration_{level}.pt"


def info(level, spec, model_id):
    return dict(training=spec["splits"]["train"], model=model_id, n=TRAIN_N, seed=SEED, ridge=RIDGE,
                times=op.times(level), sources=list(SOURCES), batch=s.BS, labels_used=False, clean_only=True,
                code=s.signatures(__file__, c.__file__, cues.__file__, op.__file__))


def read(level, spec, model_id):
    tag = info(level, spec, model_id)
    meta = s.read(c.DOC/f"fit_{level}.json")
    if meta["definition"] != tag or meta["sha256"] != s.sha(file(level)):
        raise ValueError("Mismatched calibration")
    weights = s.load(file(level), [s.json_hash(tag)])
    if any(w.shape != (20, 28) or not torch.isfinite(w).all() for w in weights.values()):
        raise ValueError("Broken fitted filter")
    return {k: v.to(DEVICE) for k, v in weights.items()}, meta


@torch.no_grad()
def main(level):
    start = time.monotonic()
    spec, model, _, identity = c.init()
    prior = model.purifier
    tag = info(level, spec, identity["model"])
    samples, digest = c.val.data.paired(spec, "train")
    index = torch.randperm(len(samples["ids"]), generator=torch.Generator().manual_seed(SEED))[:TRAIN_N]
    pool = samples["raw"][index]
    ids = [samples["ids"][i] for i in index.tolist()]
    if len(set(ids)) != TRAIN_N or not all(i.startswith("train/") for i in ids):
        raise ValueError("Invalid training subset")
    eps, eta = fields(pool, SEED+1), fields(pool, SEED+2)
    moments = [0]*20
    for j in range(0, TRAIN_N, s.BS):
        sl = slice(j, j+s.BS)
        x, e, r = (z[sl].to(DEVICE) for z in (pool, eps, eta))
        u = cues.early(model, x, r)[0]
        avg = op.blur(x)
        for k, i in enumerate(tag["times"]):
            t = torch.full((len(x),), i, device=DEVICE, dtype=torch.long)
            state = prior.process.q_sample(2*x-1, t, noise=e)
            b = prior.process.p_mean_variance(prior.noise_model, state, t, clip_denoised=True)["pred_xstart"]
            features = op.predictors(state, b, float(prior.process.alphas_cumprod[i]))
            moments[k] = moments[k]+op.moment_matrix(torch.cat((features, u, avg), 1), x-features[:, 1:])
        if j % 40 == 0:
            print("calibration", j, round(time.monotonic()-start, 1), flush=True)
    weights = {name: torch.stack([op.solve_increment(g.cpu(), n+2, RIDGE) for g in moments])
               for n, name in enumerate(SOURCES)}
    s.save(file(level), weights, [s.json_hash(tag)])
    report = dict(definition=tag, source=digest, samples=s.json_hash(ids), noise=s.ct.fingerprint([eps, eta]),
                  sha256=s.sha(file(level)), weights=s.ct.fingerprint(weights.values()))
    s.paths.write_once(c.DOC/f"fit_{level}.json", report)
    print("fit", level, report["weights"], "reserved MiB", s.gpu_memory(DEVICE), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--level", type=int, default=180, choices=(20, 180))
    main(p.parse_args().level)
