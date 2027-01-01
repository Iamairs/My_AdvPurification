from observe import ds, torch, seed_everything, evaluation_arithmetic, sdpa_kernel, SDPBackend
from advpur.research.diffpure.paired_displacement import drift
from score import readers
import csv


def sweep(anchor, wide):
    from advpur.research.diffpure.paired_displacement.model import transfer

    amp = drift.avg(anchor)
    for s in (20, 40, 60):
        k = s / 255
        for label, pred in (
            ("local", amp),
            ("pixel", anchor),
            ("max", torch.maximum(wide, anchor)),
            ("min", torch.minimum(wide, anchor)),
            ("prior", wide),
            ("priorMean", drift.avg(wide)),
        ):
            w = (1 + (pred / k) ** 4).reciprocal()
            b = anchor + w * (wide - anchor)
            yield label + str(s), b
        w = (1 + (amp / k) ** 4).reciprocal()
        b = anchor + w * (wide - anchor)
        yield "match" + str(s), transfer(b, wide, anchor)
        yield "texture" + str(s), transfer(b, wide, wide)
        yield "clip" + str(s), anchor + (wide - anchor).clamp(-k, k)
    for size in (8, 16, 24):
        r = wide - anchor
        for name, u in [
            ("tanh", size / 255 * torch.tanh(r * 255 / size)),
            ("cauchy", r / (1 + (r * 255 / size) ** 2)),
        ]:
            yield name + str(size), anchor + u


@torch.no_grad()
def explore(device):
    info = ds.cp.read(ds.mp.TABLES / "protocol.json")
    nets = readers("mstar", dict(inputs=info, network=dict(reader=ds.resources.READER)), device)
    pack = torch.load(ds.TEMP / "drift_explore.pt", map_location=device, weights_only=True)
    data = pack["views"]
    y = pack["labels"]
    x = data["clean"]["raw"]
    rows = []
    for key, v in data.items():
        for label, anchor in [("weak", v["weak2"]), ("probe", v["det1"])]:
            for name, b in sweep(anchor, v["wide"]):
                qual = ds.quality("mstar", b, x)
                rows.append(
                    dict(
                        route=key,
                        anchor=label,
                        method=name,
                        res=int((nets["resnet18"](b).argmax(1) == y).sum()),
                        vit=int((nets["vit_tiny_patch16"](b).argmax(1) == y).sum()),
                        **{h: round(float(q.mean()), 5) for h, q in qual.items()},
                    )
                )
    with (ds.DOC / "drift" / "explore.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(145010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        explore(ds.cp.only_device())
