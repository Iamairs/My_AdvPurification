"""Evaluate the single-backbone models, including removal and permutation of their internal feedback."""
import argparse
import time

import torch

import study as s
import diagnostics as val
import dev_variants as variants
import train_joint as train
import local_observations as data
from advpur.research.diffpure.shared_restore import joint

ROOT = s.ROOT/"joint_val"
DEST = s.DOC/"joint_val"


@torch.no_grad()
def hints(model, field, meta, device):
    tensors = {k: [] for k in val.ROUTES}
    for j in range(0, 413, s.BS):
        records = val.batch(meta, j)
        eps = field[j:j+s.BS].to(device)
        for rt in val.ROUTES:
            x = records["routes"][rt]["x"].to(device)
            plus, minus = model.observe(x, eps), model.observe(x, -eps)
            tensors[rt].append(torch.stack([plus, minus], dim=1).cpu())
    return {k: torch.cat(v) for k, v in tensors.items()}


def generate(model, x, hint, other, controls):
    if not model.feedback:
        out, low = model.estimate(x)
        return [("low", out)], dict(low=low)
    single = hint[:, 0]
    target = hint.mean(1)
    out, low = model.estimate(x, target)
    images = [("pair", out)]
    if controls:
        images.extend([("single", model.estimate(x, single)[0]),
                       ("shuffle", model.estimate(x, other.mean(1))[0]),
                       ("mean", model.estimate(x, model.center.expand_as(target))[0]),
                       ("off", model.estimate(x, source="none")[0]),
                       ("self", model.estimate(x, source="self")[0])])
    return images, dict(low=low)


@torch.no_grad()
def evaluate(spec, device, recipe, mode, seed, step):
    base = train.name(mode, recipe, seed)
    model, identity = train.load_net(spec, base, device, step)
    meta = val.metadata()
    net = s.paths.classifier(spec, device)
    test, old = val.previous(spec, device)
    archive, _ = data.paired(spec, "val")
    eps = data.noise(archive, "val", device)
    if s.ct.fingerprint([eps]) != data.metadata("val")["field"]:
        raise ValueError("Reference field changed")
    _, perm = variants.reference_controls(meta)
    info = dict(inputs=s.json_hash(meta), step=step, checkpoint=identity, old=old,
                controls=step == train.STEPS, permutation=s.json_hash(perm.tolist()),
                code=s.signatures(__file__, variants.__file__, val.__file__, joint.__file__))
    dest = DEST/base/str(step)
    s.paths.write_once(dest/"protocol.json", info)
    started, output, descriptors, epsilon = time.monotonic(), [], [], []
    path = ROOT/base/f"{step}.pt"
    key = [s.json_hash(info)]
    if mode != "restore" and not s.valid(path, key):
        s.save(path, hints(model, eps, meta, device), key)
    ref = s.load(path, key) if mode != "restore" else {}
    rng = torch.Generator(device="cpu").manual_seed(26077)
    t = torch.randint(0, 1000, (len(eps),), generator=rng)
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        sl, x = slice(j, j+s.BS), d["x"]
        field = eps[sl].to(device)
        if rt == "clean":
            timecode = t[sl].to(device)
            alpha = model.alpha[timecode, None, None, None]
            state = alpha.sqrt()*(2*x-1)+(1-alpha).sqrt()*field
            p = model.backbone(state, timecode)[:, :1]
            error = (field-p).square().flatten(1).mean(1)
            epsilon += [dict(sample=sid, index=int(t[j+i]), mse=float(error[i])) for i, sid in enumerate(ids)]
        hint = ref[rt][sl].to(device) if ref else None
        altered = ref[rt][perm[sl]].to(device) if ref else None
        images, vectors = generate(model, x, hint, altered, info["controls"])
        if j == 0:
            torch.testing.assert_close(images[0][1], model(x, field), rtol=0, atol=0)
        if any(float((z-x).abs().max()) > 8/255+2e-6 for _, z in images):
            raise ValueError("Incorrect joint image range")
        measured = val.measure(dict(res=net, other=test), rt, images, x, y, ids, clean, masks)
        output.extend(measured)
        if ref:
            vectors.update(single=hint[:, 0], pair=hint.mean(1))
            for source, v in vectors.items():
                pred = net.backbone.fc(v).argmax(1).tolist()
                for sid, true, predicted in zip(ids, y.tolist(), pred):
                    descriptors.append(dict(route=rt, source=source, sample=sid, label=true, res=predicted))
    val.summary(output, dest)
    if descriptors:
        s.write_rows(dest/"estimates.csv", descriptors)
        table = []
        for rt in val.ROUTES:
            for src in ("single", "pair", "low"):
                group = [r for r in descriptors if r["route"] == rt and r["source"] == src]
                if len({r["sample"] for r in group}) != 413 or len(group) != 413:
                    raise ValueError("Bad semantic counts")
                table.append(dict(route=rt, source=src, n=413, correct=sum(r["label"] == r["res"] for r in group)))
        s.write_rows(dest/"direct.csv", table)
    s.write_rows(dest/"epsilon.csv", epsilon)
    stats = dict(protocol=s.json_hash(info), n=len(epsilon), mse=sum(r["mse"] for r in epsilon)/len(epsilon))
    s.paths.write_once(dest/"complete.json", stats)
    print(base, step, round(time.monotonic()-started, 1), stats["mse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("--modes", nargs="+", choices=train.RECIPES, default=train.RECIPES)
    p.add_argument("--recipe", choices=train.VIEWS, default="mixed")
    p.add_argument("--seed", type=int, default=train.SEED)
    p.add_argument("--steps", nargs="+", type=int, choices=train.EVAL, default=train.EVAL)
    args = p.parse_args()
    settings = s.setup(args.device)
    for scheme in args.modes:
        for iteration in args.steps:
            evaluate(settings, args.device, args.recipe, scheme, args.seed, iteration)
