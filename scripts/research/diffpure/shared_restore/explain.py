"""Interventions after image generation. Includes true clean images and is never a deployment path."""
import argparse
import time

import torch
from torch.nn import functional as F

import study as s
import panels
import reference_masks
import representation as rep
import replay
from advpur.research.diffpure.shared_restore import interventions as ops

ROOT = s.ROOT/"explain"
DEST = s.DOC/"explain"
SHIFTS = ((38, -40), (-38, 40), (-42, -38), (42, 38))


def norm(d):
    return d.square().flatten(1).sum(1).sqrt()


def equal_withdrawal(aligned, area):
    """Match the withdrawal norm by reducing the larger of the two, never extrapolating."""
    a = aligned*area
    # Fixed displacements are only for constructing shifted controls; never query class or readers.
    candidates = torch.stack([area.roll(offset, (-2, -1)) & ~area for offset in SHIFTS], dim=1)
    edits = candidates*aligned[:, None]
    energy = edits.square().flatten(2).sum(2)
    index = energy.argmax(1)
    batch = torch.arange(len(a), device=a.device)
    b = edits[batch, index]
    common = torch.minimum(norm(a), norm(b))
    def reduce(x):
        return x*(common/norm(x).clamp_min(1e-10))[:, None, None, None]
    matched, shifted = reduce(a), reduce(b)
    torch.testing.assert_close(norm(matched), norm(shifted), atol=1e-5, rtol=2e-5)
    return matched, shifted, candidates[batch, index]


def components(x, z, clean, support):
    if (clean-x).abs().flatten(1).amax(1).min() <= 0:
        raise ValueError("Nonzero perturbations only")
    aligned, residual = ops.split(x, z, clean)
    near = F.max_pool2d(support.float(), 11, 1, 5).bool()
    near_edit = aligned*near
    remove, shift, shifted = equal_withdrawal(aligned, near)
    if (near & shifted).any():
        raise ValueError("Overlapping shifted control")
    examples = dict(raw=x, full=z, toward=x+aligned, remainder=x+residual,
                    only_near=torch.where(near, z, x), except_near=torch.where(near, x, z),
                    withdraw=z-near_edit, withdraw_matched=z-remove, withdraw_shift=z-shift)
    unit = 255/(x.shape[-2]*x.shape[-1])**.5
    info = dict(area=near.float().flatten(1).mean(1), shifted=shifted.float().flatten(1).mean(1),
                aligned=norm(aligned)*unit, residual=norm(residual)*unit, near=norm(near_edit)*unit,
                matched=norm(remove)*unit, shift=norm(shift)*unit)
    return {k: v.clamp(0, 1) for k, v in examples.items()}, info


def metric(net, image, labels):
    scores = net(image)
    margin = scores.gather(1, labels[:, None])[:, 0]-scores.masked_fill(F.one_hot(labels, 10).bool(), -torch.inf).amax(1)
    return scores.argmax(1), margin


def convert(data):
    if not torch.isfinite(torch.stack(list(data.values()))).all():
        raise ValueError("Nonfinite intervention")
    return {k: ([round(v, 6) for v in column.tolist()] if column.is_floating_point() else column.tolist())
            for k, column in data.items()}


def predict(nets, image, target):
    results = {}
    for n, net in nets.items():
        results[n], results[n+"_gap"] = metric(net, image, target)
    return results


def evaluate(nets, images, x, y, clean, support, ids, rt, runner=None):
    rows = []
    for method, z in images.items():
        edits, info = components(x, z, clean, support)
        for key, img in edits.items():
            results = predict(nets, img, y) if runner is None else runner(img, y)
            for name, result in results.items():
                info[name+"_"+key] = result
        values = convert(info)
        rows.extend(dict(sample=sid, label=int(y[i]), route=rt, method=method,
                         **{k: row[i] for k, row in values.items()}) for i, sid in enumerate(ids))
    return rows


@torch.no_grad()
def main(args):
    import frozen
    device = args.device
    spec = s.setup(device)
    data = panels.pack()
    ids = data["ids"]
    meta = frozen.metadata(args.group)
    if s.json_hash(ids) != meta["ids"] or not set(args.methods).issubset(meta["methods"]):
        raise ValueError("Different image archive")
    dest = DEST/args.tag
    code = s.signatures(__file__, ops.__file__, rep.__file__, reference_masks.__file__, replay.__file__)
    info = dict(input=s.json_hash(meta), group=args.group, methods=args.methods, routes=args.routes, code=code,
                status="clean-counterfactuals-only", panel=s.json_hash(s.read(panels.DEST/"protocol.json")))
    s.paths.write_once(dest/"protocol.json", info)
    support = reference_masks.get(spec, "test", ids)
    models = {n: panels.network(spec, n, device) for n in rep.NAMES}
    start = time.monotonic()
    checks = {}
    for rt in args.routes:
        rows = []
        readers = rep.NAMES if rt.startswith("res8_") else ("res", rt.split("8_")[0])
        nets = {k: models[k] for k in readers}
        runner = replay.ExactReplay(lambda image, y: predict(nets, image, y), s.BS)
        for j in range(0, len(ids), s.BS):
            sl = slice(j, j+s.BS)
            path, key = ROOT/args.tag/rt/f"{j:04d}.pt", [s.json_hash(info), rt, j]
            if not s.valid(path, key):
                original = frozen.batch(meta, rt, j)
                if original["ids"] != ids[sl]:
                    raise ValueError("Wrong order")
                images = {k: original["pixels"][k].to(device) for k in args.methods}
                x, clean = (data["views"][k][sl].to(device) for k in (rt, "clean"))
                out = evaluate(nets, images, x, data["y"][sl].to(device), clean, support[sl].to(device),
                               ids[sl], rt, runner=runner)
                s.save(path, out, key)
            rows.extend(s.load(path, key))
        path = dest/(rt+".csv")
        s.write_rows(path, rows)
        checks[rt] = s.sha(path)
        print(rt, len(rows), round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), hashes=checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("group")
    p.add_argument("tag")
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--routes", nargs="+", choices=panels.VIEWS[1:], default=panels.VIEWS[1:])
    main(p.parse_args())
