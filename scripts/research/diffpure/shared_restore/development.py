"""Evaluate registered image operators on the development cohort without reading test targets."""
import torch
from torch.nn import functional as F
import study as s
import collect_shared as collect
from advpur.research.diffpure.reference_mechanism import image_measures as im, spectral


def validation(spec):
    info = collect.metadata("val")
    if s.read(s.DOC/"shared_val_complete.json")["protocol"] != s.json_hash(info):
        raise ValueError("Incomplete development set")
    ids, y, views, _ = s.cohort(spec, "val", "cpu")
    groups = [collect.batch(info, j) for j in range(0, len(y), s.BS)]
    if [v for group in groups for v in group["ids"]] != ids or not torch.equal(y, torch.cat([g["y"] for g in groups])):
        raise ValueError("Wrong validation IDs")
    packed = {}
    for route in s.DEV:
        packed[route] = {k: torch.cat([b["records"][route][k] for b in groups]) for k in groups[0]["records"][route]}
        packed[route].update(raw=views[route])
    return ids, y, packed


def controls(block):
    x, base = block["raw"], block["ddim"]
    avg = .5*(block["plus"]+block["minus"])
    return dict(raw=x, step1=block["step1"], step5=block["step5"], step10=block["step10"],
                early_mean=avg, ddim=base, single=block["single"], pair2=block["pair2"])


@torch.no_grad()
def stats(model, out, clean, y):
    p = model(out)
    gap = p.gather(1, y[:, None]).squeeze(1)-p.masked_fill(F.one_hot(y, 10).bool(), -torch.inf).amax(1)
    return dict(hit=(p.argmax(1) == y).float(), gap=gap, **im.measures(out, clean))


@torch.no_grad()
def run():
    spec = s.setup("cpu")
    net = s.paths.classifier(spec, "cpu")
    ids, labels, data = validation(spec)
    result = []
    for route in s.DEV:
        for name, image in controls(data[route]).items():
            blocks = []
            for j in range(0, len(ids), 24):
                sl = slice(j, j+24)
                blocks.append(stats(net, image[sl], data["clean"]["raw"][sl], labels[sl]))
            table = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
            row = dict(route=route, method=name, n=len(ids), correct=int(table["hit"].sum()),
                       **{k: round(float(v.double().mean()), 7) for k, v in table.items()})
            print(route, name, row["correct"], row["ssim"], row["bright_iou"], row["rmse"], flush=True)
            result.append(row)
    s.write_rows(s.DOC/"val_baselines.csv", result)


if __name__ == "__main__":
    run()
