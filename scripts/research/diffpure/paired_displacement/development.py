"""Recompute development ablations, including an exploratory response-norm alternative."""

from score import ds, model, torch, seed_everything, evaluation_arithmetic, sdpa_kernel, SDPBackend
import csv


@torch.no_grad()
def pilot_rows(dataset, level):
    device = torch.device("cpu")
    cfg, make, net, meta = ds.prepare(dataset, device)
    pack = torch.load(ds.TEMP / f"{dataset}_{level}.pt", map_location=device, weights_only=True)
    assert pack["meta"] == meta
    sigma = model.PairedDDIM(make(level)).sigma
    z = pack["noise"]
    for route in ("clean", "adv"):
        x = pack[route]
        first, p = pack["rows"][route, 1]
        _, n = pack["rows"][route, -1]
        m = (p + n) / 2
        g = model.response(p, n, z, sigma)
        magnitude = (model.rms((p - n) / 2) / (sigma * model.rms(z))).clamp(0, 0.5)
        core = x + (m - x) / (1 - g)
        second = x + (m - x) / (1 - magnitude)
        views = dict(
            raw=x,
            first=first,
            base=p,
            positive=model.step(p, p - x),
            mean=m,
            debias=core.clamp(0, 1),
            texture=model.transfer(m, p, n),
            ours=model.combine(x, p, n, z, sigma),
            magnitude=model.transfer(second, p, n),
            step3=model.transfer(model.step(m, m - x), p, n),
        )
        for key, image in views.items():
            acc = int((net(image).argmax(1) == pack["truth"]).sum())
            quality = ds.quality(dataset, image, pack["clean"])
            yield dict(
                dataset=dataset,
                level=level,
                route=route,
                method=key,
                n=len(x),
                correct=acc,
                g=float(g.mean()),
                magnitude=float(magnitude.mean()),
                rmse=float(quality["rmse"].mean()),
                ssim=float(quality["ssim"].mean()),
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    seed_everything(450701)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        with (ds.DOC / "development.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = None
            for name, levels in (("mstar", (180, 100, 40)), ("cifar10", (70, 100, 40))):
                for level in levels:
                    for row in pilot_rows(name, level):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row.keys(), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        if row["method"] in ("base", "ours", "magnitude", "step3"):
                            print(
                                name,
                                level,
                                row["route"],
                                row["method"],
                                row["correct"],
                                round(row["rmse"], 2),
                            )
