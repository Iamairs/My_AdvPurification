"""Only the historical 200 images may enter the screening table."""

from cifar_texture_collect import (
    ds,
    torch,
    load,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    BATCH,
)
from advpur.research.diffpure.paired_displacement import cifar_transfer as tr
from summarize import save, np


def reader(device, info):
    cfg = ds.fit.config()
    net, meta = ds.cp.classifier(cfg, ds.cp.samples(cfg, "test"), device)
    assert meta["sha256"] == info["network"]["reader"]
    return net


@torch.no_grad()
def run(device):
    info, get = load("dev", device)
    net = reader(device, info)
    y = torch.tensor(info["labels"], device=device)
    rows = []
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        if i == 0:
            x = pack["raw"]
        for name, b in tr.candidates(pack):
            ok = torch.cat([net(v).argmax(1) for v in b.split(BATCH)]) == y
            qual = ds.quality("cifar10", b, x)
            rows.append(
                dict(
                    route=route,
                    method=name,
                    correct=int(ok.sum()),
                    **{k: float(u.mean()) for k, u in qual.items()},
                )
            )
    save("cifar_texture/transfer/dev_grid", rows)
    for name in dict.fromkeys(r["method"] for r in rows):
        sub = [r for r in rows if r["method"] == name]
        print(
            name,
            sub[0]["correct"],
            sum(r["correct"] for r in sub[1:]),
            *(round(float(np.mean([r[k] for r in sub[1:]])), 4) for k in ("rmse", "ssim")),
        )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(201010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
