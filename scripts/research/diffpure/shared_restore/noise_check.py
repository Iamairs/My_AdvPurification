"""Direct noise-prediction check for the unchanged prior and the integrated models."""
import argparse
import torch

import study as s
import train_joint as train
import assess_joint as val

DEST = s.DOC/"noise_check"


@torch.no_grad()
def baseline(device):
    spec = s.setup(device)
    model, identity = s.prior(spec, device)
    samples, src = train.data.paired(spec, "val")
    eps = train.data.noise(samples, "val", device)
    cfg = train.data.metadata("val")
    if s.ct.fingerprint([eps]) != cfg["field"]:
        raise ValueError("Invalid field")
    rng = torch.Generator(device="cpu").manual_seed(26077)
    t = torch.randint(0, 1000, (len(eps),), generator=rng)
    info = dict(inputs=s.json_hash(cfg), parent=identity, time=s.json_hash(t.tolist()), batch=s.BS,
                code=s.signatures(__file__, val.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    ref = []
    alpha = torch.as_tensor(model.process.alphas_cumprod, dtype=torch.float32, device=device)
    for j in range(0, len(t), s.BS):
        sl = slice(j, j+s.BS)
        x, field, time = [z[sl].to(device) for z in (samples["raw"], eps, t)]
        a = alpha[time, None, None, None]
        state = a.sqrt()*(2*x-1)+(1-a).sqrt()*field
        p = model.model(state, time)[:, :1]
        loss = (p-field).square().flatten(1).mean(1)
        ref.extend(dict(sample=sid, index=int(t[j+i]), mse=float(loss[i])) for i, sid in enumerate(samples["ids"][sl]))
    if len(ref) != 413:
        raise ValueError("Wrong validation denominator")
    s.write_rows(DEST/"prior.csv", ref)
    return ref


def compare(runs, tag):
    ref = s.read_csv(DEST/"prior.csv")
    stats = []
    for name in ["prior", *runs]:
        test = name != "prior"
        for step in (train.EVAL if test else (0,)):
            path = val.DEST/name/str(step)
            vals = s.read_csv(path/"epsilon.csv") if test else ref
            if ([(r["sample"], r["index"]) for r in vals] != [(r["sample"], r["index"]) for r in ref]
                    or len(ref) != 413):
                raise ValueError("Wrong image or temporal alignment")
            if test and abs(s.read(path/"complete.json")["mse"]-sum(float(r["mse"]) for r in vals)/len(vals)) > 1e-8:
                raise ValueError("Different validation data")
            for lo, hi in ((0, 1000), (0, 100), (100, 250), (250, 500), (500, 1000)):
                sel = [(float(a["mse"]), float(b["mse"])) for a, b in zip(ref, vals) if lo <= int(a["index"]) < hi]
                n = len(sel)
                prior = sum(a for a, b in sel)/n
                score = sum(b for a, b in sel)/n
                stats.append(dict(name=name, step=step, start=lo, end_exclusive=hi, n=n, loss=score,
                                  prior=prior, delta=score-prior, better=sum(b < a for a, b in sel)))
    s.write_rows(DEST/(tag+".csv"), stats)
    for r in stats:
        if r["n"] == 413 and r["step"] in (0, train.STEPS):
            print(r["name"], r["loss"], r["delta"], r["better"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cpu", "cuda:0"])
    p.add_argument("--models", nargs="+", default=[train.name(mode) for mode in train.RECIPES])
    p.add_argument("--tag", default="initial")
    args = p.parse_args()
    if args.device != "cpu":
        baseline(args.device)
    compare(args.models, args.tag)
