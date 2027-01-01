from observe import ds, torch, seed_everything, evaluation_arithmetic, sdpa_kernel, SDPBackend
from advpur.research.diffpure.paired_displacement import drift
from drift_dev import setup
from score import readers


@torch.no_grad()
def scan(device):
    cfg, pur, _ = setup(device)
    info = ds.cp.read(ds.mp.TABLES / "protocol.json")
    nets = readers("mstar", dict(inputs=info, network=dict(reader=ds.resources.READER)), device)
    pack = torch.load(ds.TEMP / "drift_explore.pt", map_location=device, weights_only=True)
    data = pack["views"]
    y = pack["labels"]
    z = pack["noise"]
    x = data["clean"]["raw"]
    for key, v in data.items():
        a = v["raw"]
        results = {}
        d = drift.probe(pur, a, z) - a
        for level in [20, 40, 60, 80]:
            net = ds.readout.sampler(pur.model, pur.process, cfg, level)
            out = drift.guided(net, a, z, d)
            results[level] = out.cpu()
            views = dict(out=out)
            for s in (20, 40):
                weight = (1 + (drift.avg(v["det1"]) * 255 / s) ** 4).reciprocal()
                views["local" + str(s)] = v["weak2"] + weight * (out - v["weak2"])
            for name, b in views.items():
                qual = ds.quality("mstar", b, x)
                print(
                    key,
                    level,
                    name,
                    *(int((nets[r](b).argmax(1) == y).sum()) for r in ("resnet18", "vit_tiny_patch16")),
                    *(round(float(qual[h].mean()), 3) for h in ["rmse", "ssim", "bright_iou"]),
                    flush=True,
                )
        ds.resources.save_tensor(ds.TEMP / ("drift_" + key.replace("/", "_") + ".pt"), results)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(145010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        scan(ds.cp.only_device())
