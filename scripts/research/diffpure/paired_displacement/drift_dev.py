from observe import ds, torch, seed_everything, evaluation_arithmetic, sdpa_kernel, SDPBackend, file_hash
from advpur.research.diffpure.paired_displacement.drift import avg, probe, guided


def texture(x):
    center = avg(x)
    sd = (avg(x.square()) - center.square()).clamp_min((2 / 255) ** 2).sqrt()
    return (x - center) / sd


def pilot_views(pur, x, z):
    d = probe(pur, x, z) - x
    e = probe(pur, x, torch.zeros_like(x)) - x
    weak = (x + 2 * e).clamp(0, 1)
    tex = texture(weak)
    weight = (1 + (avg(weak) * 255 / 20) ** 2).rsqrt()
    out = dict(raw=x, weak=weak, positive=(x + 2 * d).clamp(0, 1))
    for k, v in dict(
        plain=z,
        wide=z,
        half=0.5 * z,
        zero=0 * z,
        local=weight * z,
        speckle=tex,
        coupled=0.8 * tex + 0.6 * z,
        negative=-0.8 * tex + 0.6 * z,
        mix=0.5 * tex + 0.5 * z,
        low=0.3 * tex + 0.3 * z,
    ).items():
        out[k] = guided(pur, x, v, d if k != "plain" else 0 * d)
    for k in ("wide", "half", "coupled"):
        y = out[k]
        for s in (10, 20, 40):
            w = (1 + (avg(weak) * 255 / s) ** 2).reciprocal()
            out[k + str(s)] = weak + w * (y - weak)
    return out


def setup(device):
    cfg = ds.resources.configuration()
    rec = ds.cp.read(ds.inference.RECORDS / "training.json")["stages"]["direct75_120"]
    path = ds.resolve_path(rec["path"])
    assert file_hash(path) == rec["sha256"] and rec["step"] == 4000
    net, proc, _ = ds.validation.load_diffusion(
        dict(cfg, diffusion=dict(cfg["diffusion"], checkpoint=str(path))), device
    )
    return cfg, ds.readout.sampler(net, proc, cfg, 120), rec["sha256"]


@torch.no_grad()
def pilot(device):
    cfg, pur, _ = setup(device)
    train = ds.cp.read(ds.inference.RECORDS / "classifiers.json")["splits"]["train"]
    spec = cfg["classifier"]
    net, info = ds.resources.load_classifier(
        spec["checkpoint"], device, train["classes"], expected_data=train, settings=spec
    )
    assert info["sha256"] == ds.resources.READER
    x, a, y, ids = ds.development("mstar", cfg)
    z = ds.mp.field(x, 145010, device).to(device)
    x, a, y = [v.to(device) for v in (x, a, y)]
    outputs = {}
    for name, v in [("clean", x), ("adv", a)]:
        views = pilot_views(pur, v, z)
        outputs[name] = {k: b.cpu() for k, b in views.items()}
        for k, b in views.items():
            qual = ds.quality("mstar", b, x)
            print(
                name,
                k,
                int((net(b).argmax(1) == y).sum()),
                *(round(float(qual[h].mean()), 4) for h in ["rmse", "ssim", "bright_iou"]),
                flush=True,
            )
    ds.resources.save_tensor(
        ds.TEMP / "drift_dev.pt", dict(views=outputs, ids=ids, labels=y.cpu(), noise=z.cpu())
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(145010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        pilot(ds.cp.only_device())
