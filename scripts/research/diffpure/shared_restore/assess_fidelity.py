"""Evaluate different fractions of a fixed image residual and all semantic sources on val."""
import argparse
import time
import torch

import study as s
import train_fidelity as train
import diagnostics as val
import generate_joint
import dev_variants as var
import fast_measure
import replay
from advpur.research.diffpure.shared_restore import refinement


DEST = s.DOC/"fidelity_val"
ROOT = s.ROOT/"fidelity_val"
MILD = dict(gain=1.5, detail=1.25, protect=1., size=5)
MEDIUM = dict(gain=2., detail=1.5, protect=1., size=5)
SOURCES = ("pair", "single", "shuffle", "mean", "self", "off")
CONDITION = {"early": "pair", "self": "self", "none": "off"}


def readout(nets, img, y):
    results = {}
    for name, net in nets.items():
        scores = net(img)
        gap = scores.gather(1, y[:, None])[:, 0]-scores.masked_fill(
            torch.nn.functional.one_hot(y, 10).bool(), -torch.inf).amax(1)
        results[name] = scores.argmax(1)
        results[name+"_gap"] = gap
    return results


def grid(own, full):
    if not full:
        return {own: dict(source=own)}
    variants = {k: dict(source=k) for k in SOURCES}
    for key in ("pair", "self", "off"):
        for name, cfg in (("mild", MILD), ("medium", MEDIUM)):
            variants[key+"_"+name] = dict(source=key, adjust=cfg)
    return variants


class Scorer:
    def __init__(self, nets, device):
        self.nets = nets
        self.evaluate = replay.ExactReplay(lambda *args: readout(nets, *args), s.BS)
        self.fidelity = fast_measure.FixedMeasures(device)
        self.checked = set()

    def __call__(self, rt, images, x, y, ids, clean, masks):
        packed = {}
        for tag, img in images.items():
            estimated = self.fidelity(img, clean, x, *masks)
            scores = self.evaluate(img, y)
            packed[tag] = dict(**estimated, **scores, linf=(img-x).abs().flatten(1).amax(1)*255)
        matrices = torch.stack([fast_measure.pack(stats) for stats in packed.values()]).cpu()
        results = []
        for (tag, stats), part in zip(packed.items(), matrices):
            columns = fast_measure.columns(stats, part, decimals=6)
            columns["linf"] = part[-1].tolist()
            results.extend(dict(sample=sid, label=int(label), route=rt, method=tag,
                                **{k: values[i] for k, values in columns.items()})
                           for i, (sid, label) in enumerate(zip(ids, y.tolist())))
        if len(x) not in self.checked:
            direct = list(val.measure(self.nets, rt, images.items(), x, y, ids, clean, masks))
            if results != direct:
                raise ValueError("Inconsistent development scores")
            self.checked.add(len(x))
        return results


@torch.no_grad()
def evaluate(spec, device, base, step):
    model, identity = train.load_net(spec, base, device, step)
    meta = val.metadata()
    samples, src = train.first.data.paired(spec, "val")
    field = train.first.data.noise(samples, "val", device)
    if s.ct.fingerprint([field]) != train.first.data.metadata("val")["field"]:
        raise ValueError("Invalid random tensor")
    own = CONDITION[s.read(train.DEST/base/"protocol.json")["objective"]["source"]]
    options = grid(own, step == train.STEPS)
    gen = generate_joint.Generator(model, options, device)
    teacher = s.paths.classifier(spec, device)
    other, old = val.previous(spec, device)
    scorer = Scorer(dict(res=teacher, other=other), device)
    _, perm = var.reference_controls(meta)
    info = dict(inputs=s.json_hash(meta), model=identity, method=own, options=options, old=old,
                permutation=s.json_hash(perm.tolist()), code=s.signatures(
                    __file__, generate_joint.__file__, train.__file__, val.__file__, refinement.__file__,
                    fast_measure.__file__, replay.__file__))
    dest = DEST/base/str(step)
    s.paths.write_once(dest/"protocol.json", info)
    output, direct, noise, start = [], [], [], time.monotonic()
    t = torch.randint(0, 1000, (len(field),), generator=torch.Generator().manual_seed(26077))
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, key = ROOT/base/str(step)/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, key):
            sl, x = slice(j, j+s.BS), d["x"]
            eps = field[sl].to(device)
            z = {"clean": "raw", "pgd": "raw_current", "old": "raw_old"}[rt]
            if not torch.equal(x.cpu(), samples[z][sl]):
                raise ValueError("Changed development sample order")
            alt = (samples[z][perm[sl]].to(device), field[perm[sl]].to(device))
            outs, readings = gen(x, eps, alt)
            if j == 0 and rt == "pgd":
                for k, cfg in options.items():
                    if cfg["source"] not in ("mean", "shuffle"):
                        torch.testing.assert_close(outs[k], generate_joint.deployed(model, cfg)(x, eps),
                                                   atol=0, rtol=0)
            rows = scorer(rt, outs, x, y, ids, clean, masks)
            vectors, losses = [], []
            for name, vec in readings.items():
                scores = teacher.backbone.fc(vec.to(device))
                vectors += [dict(route=rt, sample=sid, label=a, source=name, predicted=b)
                            for sid, a, b in zip(ids, y.tolist(), scores.argmax(1).tolist())]
            if rt == "clean":
                code = t[sl].to(device)
                a = model.alpha[code, None, None, None]
                state = a.sqrt()*(2*x-1)+(1-a).sqrt()*eps
                error = (model.backbone(state, code)[:, :1]-eps).square().flatten(1).mean(1)
                losses = [dict(sample=sid, index=int(t[j+i]), mse=float(error[i])) for i, sid in enumerate(ids)]
            s.save(path, dict(rows=rows, vectors=vectors, noise=losses), key)
        entry = s.load(path, key)
        output.extend(entry["rows"])
        direct.extend(entry["vectors"])
        noise.extend(entry["noise"])
    if max(r["linf"] for r in output) > 8.001 or len(noise) != len(field):
        raise ValueError("Incorrect range or denominator")
    val.summary(output, dest)
    if direct:
        s.write_rows(dest/"estimates.csv", direct)
        summary = []
        for rt in val.ROUTES:
            for src in sorted({r["source"] for r in direct}):
                group = [r for r in direct if r["source"] == src and r["route"] == rt]
                if [r["sample"] for r in group] != samples["ids"]:
                    raise ValueError("Mismatched identities")
                summary.append(dict(route=rt, source=src, n=len(group),
                                    correct=sum(r["label"] == r["predicted"] for r in group)))
        s.write_rows(dest/"direct.csv", summary)
    s.write_rows(dest/"epsilon.csv", noise)
    statistics = dict(protocol=s.json_hash(info), n=len(field), mse=sum(r["mse"] for r in noise)/len(noise))
    s.paths.write_once(dest/"complete.json", statistics)
    print(base, step, own, round(time.monotonic()-start, 1), statistics["mse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=train.RECIPES)
    p.add_argument("--seed", type=int, default=train.SEED)
    p.add_argument("--initial", type=int, default=train.first.SEED)
    args = p.parse_args()
    settings = s.setup(args.device)
    for scheme in args.modes:
        for step in train.signal.EVAL:
            evaluate(settings, args.device, train.name(scheme, args.seed, args.initial), step)
