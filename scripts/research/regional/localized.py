"""Positive localization control. Restrict a fixed perturbation to 8 of 16 tiles."""

import pandas as pd
import torch
import torch.nn.functional as F
from study import data, model, record
from train import config

from advpur.common.config import resolve_path
from advpur.research.regional.routing import attention, restore, routes, structure


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    r = cfg["regional"]
    out = resolve_path(r["output"])
    clf, views, y, ids, meta = data(cfg, "test")
    g = torch.Generator().manual_seed(6193)
    active = torch.rand(len(ids), 16, generator=g).argsort(1) < 8
    meta.update(
        mask_seed=6193,
        active_count=8,
        tile_size=32,
        batch=64,
        scope="synthetic localization positive control",
        weights={},
    )
    rows = []
    for seed in r["seeds"]:
        net, digest = model(cfg, seed)
        meta["weights"][seed] = digest
        for i in range(0, len(ids), 64):
            sl = slice(i, i + 64)
            ref = views["clean"][sl].cuda()
            selected = active[sl].cuda()
            mask = F.interpolate(selected.float().view(-1, 1, 4, 4), scale_factor=32)
            for name in ("pgd", "autoattack"):
                x = torch.lerp(ref, views[name][sl].cuda(), mask)
                d, a = net(x)
                tile = F.avg_pool2d(a, 4).flatten(1)
                pos = tile[selected].reshape(-1, 8)
                neg = tile[~selected].reshape(-1, 8)
                diff = pos[:, :, None] - neg[:, None, :]
                auc = ((diff > 0).float() + 0.5 * (diff == 0).float()).mean((1, 2))
                w = routes(structure(x), a, attention(clf, x), x.shape[-2:])
                outputs = {
                    key: restore(x, d, w[key])
                    for key in ("uniform", "A", "joint", "shift")
                }
                outputs["raw"] = x
                values = {"auc": auc, "active": pos.mean(1), "inactive": neg.mean(1)}
                for key, z in outputs.items():
                    values[key] = (clf(z).argmax(1) == y[sl].cuda()).float()
                for sid, vals in zip(
                    ids[sl], torch.stack(list(values.values()), 1).tolist()
                ):
                    rows.append(
                        dict(
                            seed=seed, view=name, sample=sid, **dict(zip(values, vals))
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "localized.csv", index=False)
    record(out / "localized.json", meta)
    print(frame.groupby("view").mean(numeric_only=True).round(5).to_string())


if __name__ == "__main__":
    main()
