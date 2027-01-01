"""Score all exploratory observations without repeating diffusion."""

from observe import (
    atomic_json,
    ds,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
)
from score import readers
from summarize import save
from advpur.research.diffpure.paired_displacement import drift


@torch.no_grad()
def run(device):
    info = ds.cp.read(ds.mp.TABLES / "protocol.json")
    nets = readers("mstar", dict(inputs=info, network=dict(reader=ds.resources.READER)), device)
    rows = []
    for stage in ("dev", "explore"):
        pack = torch.load(ds.TEMP / f"drift_{stage}.pt", map_location=device, weights_only=True)
        data = pack["views"]
        y = pack["labels"]
        x = data["clean"]["raw"]

        def record(key, name, b, level):
            qual = ds.quality("mstar", b, x)
            rows.append(
                dict(
                    stage=stage,
                    route=key,
                    method=name,
                    entry=level,
                    n=len(y),
                    res=int((nets["resnet18"](b).argmax(1) == y).sum()),
                    vit=int((nets["vit_tiny_patch16"](b).argmax(1) == y).sum()),
                    **{k: float(v.mean()) for k, v in qual.items()},
                )
            )

        for key, v in data.items():
            for name, b in v.items():
                record(key, name, b, "")
            if stage == "explore":
                scan = torch.load(
                    ds.TEMP / ("drift_" + key.replace("/", "_") + ".pt"),
                    map_location=device,
                    weights_only=True,
                )
                for level, out in scan.items():
                    record(key, "guided", out, level)
                    for s in (20, 40):
                        weight = (1 + (drift.avg(v["det1"]) * 255 / s) ** 4).reciprocal()
                        record(key, "local" + str(s), v["weak2"] + weight * (out - v["weak2"]), level)
        atomic_ids = dict(
            seed=145010,
            ids=pack["ids"],
            labels=y.tolist(),
            field=ds.resources.tensor_digest([pack["noise"].cpu()]),
        )
        atomic_json(ds.DOC / "drift" / f"{stage}_ids.json", atomic_ids)
    save("drift/pilot", rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(145010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(ds.cp.only_device())
