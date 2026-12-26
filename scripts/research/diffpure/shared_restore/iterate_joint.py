"""Intervene on refresh, shrinkage and step count while holding the U-Net weights fixed."""
import argparse
import time

import torch

import study as s
import train_joint as train
import diagnostics as val
import generate_joint
from advpur.research.diffpure.shared_restore import guided, refinement


DEST = s.DOC/"iterate_joint"
ROOT = s.ROOT/"iterate_joint"
GUARD = dict(size=5, gain=3., detail=2., protect=1.)


def options():
    for source in ("early", "refresh", "self"):
        for i in (1, 2, 4):
            if source == "refresh" and i == 1:
                continue
            for key, adjust in (("unit", {}), ("safe", GUARD)):
                name = f"{source}_{i}_{key}"
                cfg = dict(adjust, steps=i, refresh=source == "refresh",
                           source="self" if source == "self" else "early")
                yield name, cfg


def generate(gen, x, eps):
    images = {}
    hint = gen.high(x, eps)["pair"]
    for key, adjust in (("unit", {}), ("safe", GUARD)):
        for source in ("early", "refresh", "self"):
            z = x
            for step in range(1, 5):
                if source == "self":
                    proposal = gen.current(z)["image"]
                else:
                    v = gen.high(z, eps)["pair"] if source == "refresh" and step > 1 else hint
                    proposal = gen.low(z, v)["image"]
                z = refinement.correct(z, proposal, **adjust)
                if step > 1:
                    z = guided.box(x, z)
                if step in (1, 2, 4) and (step > 1 or source != "refresh"):
                    images[f"{source}_{step}_{key}"] = z
    return images


@torch.no_grad()
def main(spec, base, device):
    model, identity = train.load_net(spec, base, device)
    if not model.feedback:
        raise ValueError("Needs internal feedback trained with the denoiser")
    gen = generate_joint.Generator(model, {"out": dict(source="pair")}, device)
    meta = val.metadata()
    samples, src = train.data.paired(spec, "val")
    field = train.data.noise(samples, "val", device)
    if s.ct.fingerprint([field]) != train.data.metadata("val")["field"]:
        raise ValueError("Unexpected validation noise")
    net = s.paths.classifier(spec, device)
    other, old = val.previous(spec, device)
    grid = dict(options())
    info = dict(inputs=s.json_hash(meta), model=identity, old=old, grid=grid, scope="validation_only",
                code=s.signatures(__file__, refinement.__file__, generate_joint.__file__, guided.__file__))
    dest = DEST/base
    s.paths.write_once(dest/"protocol.json", info)
    start, output = time.monotonic(), []
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, key = ROOT/base/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, key):
            x = d["x"]
            eps = field[j:j+s.BS].to(device)
            images = generate(gen, x, eps)
            if set(images) != set(grid):
                raise ValueError("Missing validation arm")
            if j == 0 and rt == "pgd":
                for k, cfg in grid.items():
                    expected = refinement.IntegratedRestore(model, **cfg)(x, eps)
                    torch.testing.assert_close(images[k], expected, rtol=0, atol=0)
            if any(float((z-x).abs().max()) > 8/255+2e-6 for z in images.values()):
                raise ValueError("Exceeded global edit limit")
            rows = list(val.measure(dict(res=net, other=other), rt, images.items(), x, y, ids, clean, masks))
            s.save(path, rows, key)
        output.extend(s.load(path, key))
        if rt == "old" and j % 200 == 0:
            print(base, j, round(time.monotonic()-start, 1), flush=True)
    val.summary(output, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    settings = s.setup(args.device)
    for name in args.models:
        main(settings, name, args.device)
