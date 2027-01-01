from observe import ds, torch, seed_everything, evaluation_arithmetic, sdpa_kernel, SDPBackend
from advpur.research.diffpure.paired_displacement import drift
from drift_dev import setup
from score import readers


@torch.no_grad()
def explore(device):
    cfg, pur, _ = setup(device)
    part, data, info = ds.take_mstar(cfg, True)
    nets = readers("mstar", dict(inputs=info, network=dict(reader=ds.resources.READER)), device)
    x = part.clean[:60].to(device)
    y = part.labels[:60].to(device)
    z = ds.mp.field(x, 145010, device).to(device)
    gen = torch.Generator(device=device).manual_seed(1515)
    fields = [torch.randn(x.shape, device=device, generator=gen) for _ in range(10)]
    all_views = {}
    for key in [
        "clean",
        "resnet18/pgd_8_255",
        "vit_tiny_patch16/pgd_8_255",
        "vit_tiny_patch16/fgsm_8_255",
    ]:
        a = data[key][:60].to(device)
        d = drift.probe(pur, a, z) - a
        e = drift.probe(pur, a, 0 * z) - a
        wide = drift.guided(pur, a, z, d)
        v = dict(raw=a, wide=wide)
        for k, mode in [("det", 0), ("sto", 1), ("amp", 2)]:
            cur = a
            for i, f in enumerate(fields):
                cur = drift.probe(pur, cur, mode * f)
                if i in (0, 1, 3, 7):
                    v[k + str(i + 1)] = cur
        for n in (2, 3, 4, 6):
            v["weak" + str(n)] = (a + n * e).clamp(0, 1)
        for name in ("det4", "sto4", "weak2", "weak4"):
            anchor = v[name]
            for s in (20, 40):
                weight = (1 + (drift.avg(anchor) * 255 / s) ** 2).reciprocal()
                v[name + "w" + str(s)] = anchor + weight * (wide - anchor)
            v[name + "25"] = 0.75 * anchor + 0.25 * wide
        all_views[key] = {k: b.cpu() for k, b in v.items()}
        for k, b in v.items():
            qual = ds.quality("mstar", b, x)
            print(
                key,
                k,
                *(int((nets[r](b).argmax(1) == y).sum()) for r in ("resnet18", "vit_tiny_patch16")),
                *(round(float(qual[h].mean()), 3) for h in ["rmse", "ssim", "bright_iou"]),
                flush=True,
            )
    ds.resources.save_tensor(
        ds.TEMP / "drift_explore.pt",
        dict(views=all_views, ids=part.ids[:60], labels=y.cpu(), noise=z.cpu()),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(145010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        explore(ds.cp.only_device())
