"""Paired non-adversarial controls for the DDIM response. Uses only the archived validation differences."""
import sys
import time

import torch

from common import DOC, OUT, begin, fetch, gpu_memory, json_hash, load, paths, read, reg, save, sha, tr, valid, write_rows
from sweep import cohort, BS
from time_series import STEPS, paired, replay
import time_series
from transfer import heads
from advpur.research.diffpure.reference_mechanism import spectral

SEED = 616903
ROUTES = ("pgd", "sign", "roll")


def inputs(x, paired_input):
    rng = torch.Generator().manual_seed(SEED)
    diff = paired_input-x
    random_signs = 2*torch.randint(2, diff.shape, generator=rng)-1
    offsets = torch.randint(16, 113, (len(x), 2), generator=rng)
    shifted = torch.stack([im.roll(d.tolist(), (-2, -1)) for im, d in zip(diff, offsets)])
    variants = dict(pgd=diff, sign=diff*random_signs, roll=shifted)
    controlled = {}
    for route, v in variants.items():
        torch.testing.assert_close(spectral.size(v), spectral.size(diff))
        obs = x+v
        clipped = ((obs < 0) | (obs > 1)).flatten(1).float().mean(1)
        z = obs.clamp(0, 1) if route != "pgd" else paired_input
        if (z-x).abs().max() > 8/255+2e-6:
            raise ValueError("Unexpected input amplitude")
        controlled[route] = z, clipped
    return controlled


@torch.no_grad()
def main(device):
    spec = begin(device)
    ids, y, views, eps = cohort(spec, "val", device)
    val = fetch(spec, "val", "clean")
    assert val["ids"] == ids and len(ids) == 413
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    estimators = heads(spec, "cpu")
    fc = paths.classifier(spec, "cpu").backbone.fc
    meta = dict(parent=json_hash(read(DOC/"time_heads.json")), script=sha(__file__), code=sha(time_series.__file__),
                data=json_hash(ids), source=json_hash(spec), device=device, torch=str(torch.__version__),
                seed=SEED, routes=list(ROUTES), bs=BS, times=STEPS, roll=[16, 112], spectrum=sha(spectral.__file__))
    paths.write_once(DOC/"trajectory_control.json", meta)
    start, root = time.monotonic(), OUT/"trajectory_control"
    controls = inputs(views["clean"], views["pgd"])
    parts = []
    for j in range(0, len(y), BS):
        path, key = root/f"{j:04d}.pt", [json_hash(meta), j]
        if not valid(path, key):
            sl = slice(j, j+BS)
            x, noise = views["clean"][sl].to(device), eps[sl].to(device)
            base = replay(pur, net, x, noise)
            block = {"clean": dict(stats=base[0].cpu())}
            for route, (image, clipping) in controls.items():
                z = image[sl].to(device)
                obs = replay(pur, net, z, noise)
                info = paired(pur, net, x, z, noise, base, obs)
                low, _ = spectral.split_edit(z-x)
                block[route] = dict(stats=obs[0].cpu(), clipping=clipping[sl], perturb=spectral.size(z-x).cpu(),
                                    low_rms=spectral.size(low).cpu(), **info)
            save(path, block, key)
            if j % 60 == 0:
                print(j, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        parts.append(load(path, key))
    def stacked(route, k):
        return torch.cat([p[route][k] for p in parts])
    rows, items = [], []
    for route in ROUTES:
        features = stacked(route, "stats")
        clean = stacked("clean", "stats")
        num = len(y)
        decisions = []
        for i, t in enumerate(STEPS):
            fit = estimators[i]
            target = fit(reg.select(features[:, i]))
            stable = fit(reg.select(clean[:, i]))
            pred = fc(target).argmax(1)
            decisions.append(pred)
            row = dict(route=route, n=num, step=i+1, t=t, correct=int((pred == y).sum()),
                       drift=float((target-stable).square().mean()),
                       **{k: float(stacked(route, k).mean()) for k in ("clipping", "perturb", "low_rms")},
                       **{k: float(stacked(route, k)[:, i].mean()) for k in
                          ("state_rms", "image_rms", "residual_cos", "input_cos", "retention")})
            rows.append(row)
        fields = {k: stacked(route, k) for k in ("image_rms", "input_cos", "perturb", "low_rms", "clipping")}
        for j, sid in enumerate(ids):
            items.append(dict(sample=sid, label=int(y[j]), route=route, first=int(decisions[0][j]),
                              last=int(decisions[-1][j]), first_rms=float(fields["image_rms"][j, 0]),
                              last_rms=float(fields["image_rms"][j, -1]),
                              first_cos=float(fields["input_cos"][j, 0]), last_cos=float(fields["input_cos"][j, -1]),
                              **{k: float(fields[k][j]) for k in ("perturb", "low_rms", "clipping")}))
        print(rows[-20], rows[-1], flush=True)
    write_rows(DOC/"trajectory_control.csv", rows)
    write_rows(DOC/"trajectory_control_items.csv", items)


if __name__ == "__main__":
    main(sys.argv[1])
