"""Offline causal checks of the original classifier on matched clean-chip composites."""

import time

import numpy as np
import pandas as pd
import torch
from adaptive_stats import azimuths, bootstrap
from context_probe import archive, load, setup
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.context import center_mask, corner_mask, donors


def summarize(df, angles, out):
    key = ["part", "match"]
    df["center"] = (df.label == df.pred).astype(int)
    df["outer"] = ((df.guest == df.pred) & (df.guest != df.label)).astype(int)
    df["original"] = (df.raw == df.label).astype(int)
    df["changed"] = (df.raw != df.pred).astype(int)
    df["loss"] = df.original - df.center
    cols = ["original", "center", "outer", "changed", "loss", "rms", "delta_az"]
    for subset, tag in [(df, "overall"), (df[df.original == 1], "original_correct")]:
        g = subset.groupby(key)
        result = g[cols].mean()
        result["n"] = g.size()
        result["chips"] = g["sample"].nunique()
        result.to_csv(out / f"{tag}.csv")
    df.groupby(["part", "label", "guest"])[cols].mean().to_csv(out / "pairs.csv")
    df.groupby(["part", "label", "match"])[cols].mean().to_csv(out / "classes.csv")
    # Only compare like-sized vs differently-sized donors on the same center samples.
    # Each central chip contributes a class-averaged condition exactly once.
    matrices = []
    for part, group in df.groupby("part"):
        tab = group.groupby(["sample", "match"])[cols].mean().unstack("match")
        tab = tab.dropna()
        if tab.empty:
            raise ValueError("No matched comparisons")
        a = angles.loc[tab.index]
        v = tab["center"]["same_size"] - tab["center"]["other_size"]
        w = tab["outer"]["other_size"] - tab["outer"]["same_size"]
        for name, score in (
            ("center_same_minus_other", v),
            ("donor_other_minus_same", w),
        ):
            ci = bootstrap(
                score.to_numpy()[:, None] * 100, a["class"], np.floor(a.az / 30)
            )[0]
            matrices.append([part, name, len(score), 100 * score.mean(), *ci])
    pd.DataFrame(
        matrices, columns=["part", "metric", "n", "delta_pp", "lo_30", "hi_30"]
    ).to_csv(out / "matched.csv", index=False)
    print(pd.read_csv(out / "overall.csv").round(3).to_string(index=False), flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    cfg = config()
    s, root, primary, meta = setup(cfg)
    device = s["device"]
    for split in ("val", "test"):
        path = root / "swap" / split
        path.mkdir(exist_ok=True, parents=True)
        x, pop, info = load(cfg, split, meta)
        x = x.to(device)
        clf, ident = load_classifier(
            cfg["paths"]["base_classifier"], device, expected_classes=info["classes"]
        )
        clf = clf.eval()
        if ident["sha256"] != meta["classifier"]:
            raise ValueError("Unexpected classifier")
        ids = pop["sample"].tolist()
        az = azimuths(cfg, ids, split=split)
        theta = torch.as_tensor(az.az.to_numpy(copy=True), dtype=torch.double)
        label = torch.as_tensor(pop.label.to_numpy(copy=True))
        size = pop["size"].to_numpy()
        index = donors(label, theta)
        if (
            not torch.all(label[index] == torch.arange(len(info["classes"])))
            or (index == torch.arange(len(label))[:, None]).any()
        ):
            raise ValueError("Incomplete donor pairing")
        orig = torch.cat([clf(v).argmax(1).cpu() for v in x.split(s["batch"])])
        if split == "test":
            raw = pd.read_csv(primary / f"pred_{s['seed']}.csv")
            raw = raw[raw.view == "clean"].drop_duplicates("sample").set_index("sample")
            if not np.array_equal(orig.numpy(), raw.loc[ids].raw_pred):
                raise ValueError("Different unmodified predictions")
        masks = {f"disk_{r}": center_mask(x, r, s["transition"]) for r in s["radii"]}
        masks["corners"] = corner_mask(x, s["patch"], s["transition"])
        protocol = {
            "data": info,
            "cfg": cfg,
            "classifier": ident["sha256"],
            "device": device,
            "precision": "FP32 tensors, same layout and backend as original",
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "torch": str(torch.__version__),
            "order": file_hash(primary / "protocol.json"),
            "scope": "offline clean-chip swaps, no changes to the purification pipeline",
            "mask_mean": {key: float(v.mean()) for key, v in masks.items()},
        }
        record(path / "protocol.json", protocol)
        t0 = time.monotonic()
        rows = []
        for part, mask in masks.items():
            for c in range(index.size(1)):
                sel = index[:, c]
                changes = []
                for pos in range(0, len(x), s["batch"]):
                    sl = slice(pos, pos + s["batch"])
                    source = x[sl]
                    bg = x[sel[sl].to(x.device)]
                    z = torch.lerp(bg, source, mask)
                    rms = 255 * (source - z).square().mean((1, 2, 3)).sqrt()
                    pred = clf(z).argmax(1)
                    changes.append(torch.stack((pred, rms), 1).cpu())
                values = torch.cat(changes).numpy()
                match = np.where(
                    label.numpy() == c,
                    "same_class",
                    np.where(size[sel.numpy()] == size, "same_size", "other_size"),
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "part": part,
                            "sample": ids,
                            "donor": pop["sample"].to_numpy()[sel.numpy()],
                            "match": match,
                            "label": label.numpy(),
                            "guest": c,
                            "raw": orig.numpy(),
                            "pred": values[:, 0].astype(int),
                            "rms": values[:, 1],
                            "delta_az": ((theta - theta[sel] + 180) % 360 - 180)
                            .abs()
                            .numpy(),
                        }
                    )
                )
            print(split, part, round(time.monotonic() - t0, 1), flush=True)
        frame = pd.concat(rows, ignore_index=True)
        if frame.duplicated(["sample", "part", "guest"]).any() or len(frame) != len(
            ids
        ) * 10 * len(masks):
            raise ValueError("Incomplete intervention")
        frame.to_csv(path / "pred.csv", index=False)
        summarize(frame, az, path)
        archive(path)


if __name__ == "__main__":
    main()
