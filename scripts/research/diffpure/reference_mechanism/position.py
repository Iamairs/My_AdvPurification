"""Paired position diagnostic. Translate the observation, optionally the Gaussian field too."""
import sys

import torch

from common import (DOC, begin, capture, fetch, gpu_memory, json_hash, load, paths, read,
                    reg, ro, sha, tr, write_rows)
from paired_readouts import draws, paired
from transfer import DEST, ROOT, ROUTES, inputs, readers
from sweep import filters

OFFSETS = ((0, 0), (2, -2), (4, -4), (8, -8), (-8, 8), (0, 12), (12, 0))


@torch.no_grad()
def main(device):
    spec = begin(device)
    net, _, group, _ = readers(spec, device)
    pur = paths.purifier(spec, device)
    teacher = fetch(spec, "train", "clean")
    fit = ro.SemanticReference(reg.select(teacher["stats"][:, 1]), teacher["deep"][:, 0]).to(device)
    fc = net.backbone.fc
    prior = read(DEST/"protocol.json")
    assert prior["data"] == json_hash(group)
    meta = dict(parent=json_hash(prior), offsets=[list(a) for a in OFFSETS], level=180,
                shift="reflection", seed=group["noise"], script=sha(__file__), code=sha(capture.__file__),
                reference=sha(ro.__file__), transforms=sha(filters.__file__), device=device)
    paths.write_once(DOC/"position.json", meta)
    blocks = []
    for j in range(0, 200, 10):
        b = inputs(group, j)
        base = load(ROOT/"base"/f"{j:04d}.pt", [meta["parent"], "base", j])
        eps = torch.randn(b["views"]["clean"]["x"].shape, device=device,
                          generator=torch.Generator(device=device).manual_seed(group["noise"]+100*j))
        blocks.append((b, base, eps))
    labels = torch.cat([b["labels"] for b, _, _ in blocks]).cpu()
    ids = group["ids"]
    ix = draws(labels)
    rows, detail = [], []
    for rt in ROUTES:
        baseline = None
        for dy, dx in OFFSETS:
            for field in (("fixed", "moved") if (dy or dx) else ("fixed",)):
                values = []
                for b, base, eps in blocks:
                    x = b["views"][rt]["x"].to(device)
                    if dy or dx:
                        x = capture.shift(x, dy, dx)
                    noise = capture.shift(eps, dy, dx) if field == "moved" else eps
                    first = filters.transform("dm_180", pur, x, noise)
                    ref = fit(reg.select(tr.responses(net, first)[0]))
                    if not (dy or dx):
                        torch.testing.assert_close(first.cpu(), base["images"][rt], atol=0, rtol=0)
                        torch.testing.assert_close(ref.cpu(), base["targets"][rt][0], atol=1e-5, rtol=1e-5)
                    values.append(torch.stack([net(x).argmax(1), fc(ref).argmax(1)]).cpu())
                pred = torch.cat(values, 1)
                if baseline is None:
                    baseline = pred
                for m, method in enumerate(("raw", "joint")):
                    ok = pred[m] == labels
                    rows.append(dict(route=rt, method=method, dy=dy, dx=dx, field=field,
                                     correct=int(ok.sum()), switches=int((pred[m] != baseline[m]).sum()),
                                     **paired(ok.numpy(), (baseline[m] == labels).numpy(), ix)))
                for i, sid in enumerate(ids):
                    detail.append(dict(route=rt, sample=sid, label=int(labels[i]), dy=dy, dx=dx, field=field,
                                       raw=int(pred[0, i]), joint=int(pred[1, i])))
            print(rt, dy, dx, int(rows[-1]["correct"]), gpu_memory(device), flush=True)
    write_rows(DOC/"position.csv", rows)
    write_rows(DOC/"position_items.csv", detail)


if __name__ == "__main__":
    main(sys.argv[1])
