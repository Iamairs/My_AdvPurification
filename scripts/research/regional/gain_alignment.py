"""Measure where the fixed policies actually spend their DDIM budget."""

import pandas as pd
import torch
from gain_eval import cohort, read
from study import data, model
from train import config

from advpur.common.config import resolve_path
from advpur.research.regional.gain import GainRouter, features


def corr(x, y):
    x = x - x.mean(1, keepdim=True)
    y = y - y.mean(1, keepdim=True)
    return torch.nn.functional.cosine_similarity(x, y)


def measure(router, f, beta):
    maps = router.allocations(f, (128, 128), beta)
    fields = {k: v.flatten(1) for k, v in maps.items()}
    att = fields["attention"]
    k = att.size(1) // 4
    top = att.topk(k).indices
    bottom = att.topk(k, largest=False).indices
    values = []
    for key in ["attention", "benefit", "gain", "gain_shift", "gated_attention"]:
        w = fields[key]
        high = w.gather(1, top).mean(1)
        low = w.gather(1, bottom).mean(1)
        values.append(
            torch.stack(
                [
                    180 + 60 * high,
                    180 + 60 * low,
                    corr(att, w),
                    corr(fields["benefit"], w),
                    60 * w.std(1),
                ],
                1,
            )
        )
    return torch.stack(values, 1).cpu()


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    root = resolve_path(cfg["gain"]["output"])
    ckpt = torch.load(root / "router.pt", map_location="cpu", weights_only=True)
    beta = ckpt["beta"]
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    if digest != ckpt["restorer"] or read(root / "test.json")["beta"] != beta:
        raise ValueError("Different router")
    router = GainRouter(**ckpt["params"]).cuda()
    clf, views, y, ids, meta = data(cfg, "test")
    views, _, _, _ = cohort(cfg, meta, views, y, ids, digest)
    val = torch.load(root / "val.pt", map_location="cpu", weights_only=True)["features"]
    rows = []
    for split, inputs in [
        ("val", {"clean": val[:, 0], "pgd10": val[:, 1]}),
        ("test", views),
    ]:
        for view, tensor in inputs.items():
            batches = []
            for x in tensor.split(cfg["gain"]["batch"]):
                f = features(x.cuda(), clf, net) if split == "test" else x.cuda()
                batches.append(measure(router, f, beta))
            scores = torch.cat(batches)
            for name, result in zip(
                ["attention", "benefit", "gain", "gain_shift", "gated_attention"],
                scores.unbind(1),
            ):
                rows.append(
                    [
                        split,
                        view,
                        name,
                        len(result),
                        *result.mean(0).tolist(),
                        (result[:, 2] < 0).float().mean().item(),
                    ]
                )
    table = pd.DataFrame(
        rows,
        columns=[
            "split",
            "view",
            "method",
            "n",
            "T_top",
            "T_bottom",
            "corr_att",
            "corr_benefit",
            "T_sd",
            "negative_att_fraction",
        ],
    )
    print(table.round(3).to_string(index=False))
    table.to_csv(root / "alignment.csv", index=False)


if __name__ == "__main__":
    main()
