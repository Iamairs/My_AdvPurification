"""Fit single-image local recovery scores only on the verified old training pairs."""

import torch
from adaptive_protocol import read
from benefit_collect import load_parts, setup
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.benefit import BenefitMap, fit, normalized

VARIANTS = ("structure", "change", "additive", "joint")


def parameters(s):
    return {
        k: v
        for k, v in s.items()
        if k not in ("stage", "device", "threads", "tile_batch", "batch")
    }


def load_benefit(cfg, device="cpu"):
    s, root = setup(cfg)
    lock = read(root / "fit.json")
    if (
        lock["settings"] != parameters(s)
        or lock["weights"] != file_hash(root / "regression.pt")
        or lock["pairs"] != cfg["regional"]["pairs_sha256"]
        or lock["classifier"]["target"] != cfg["classifier"]["sha256"]
        or len(lock["ids"]) != 2334
        or any(
            lock["sources"][name]
            != file_hash(root / "train" / f"{name}_pgd10" / "hashes.json")
            for name in s["source"]
        )
    ):
        raise ValueError("Changed local calibration")
    v = torch.load(root / "regression.pt", map_location="cpu", weights_only=True)
    net = (
        BenefitMap(v["params"], s["grid"], s["transform"])
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    return net, v["templates"], lock


def fit_data(data, s):
    x = torch.cat([obs["stable"] for obs in data])
    a = torch.cat([obs["change"] for obs in data])
    labels = torch.cat(
        [torch.cat([obs["sensitivity"], obs["benefit"]], 1) for obs in data]
    )
    w = {kind: fit(x, a, labels, kind, s["ridge"]) for kind in VARIANTS}
    templates = normalized(labels).mean(0, keepdim=True)
    if (
        any(v.size(0) != 2 or not v.isfinite().all() for v in w.values())
        or not templates.isfinite().all()
    ):
        raise ValueError("Bad regression")
    return {"params": w, "templates": templates}


def main():
    cfg = config()
    s, root = setup(cfg)
    torch.set_num_threads(s["threads"])
    if s["stage"] != "train" or s["source"] != ["old", "target"]:
        raise ValueError("Both training readouts required")
    if (root / "fit.json").is_file():
        _, _, lock = load_benefit(cfg)
        print("Existing calibration", lock["weights"])
        return
    samples = []
    sources = {}
    classifiers = {}
    base = None
    for name in s["source"]:
        folder = root / "train" / f"{name}_pgd10"
        meta, obs = load_parts(folder)
        if (
            meta["settings"] != s
            or meta["source"]["data"]["split"] != "train"
            or meta["view"] != "pgd10"
            or meta["name"] != name
            or len(meta["ids"]) != 2334
            or len(set(meta["ids"])) != 2334
            or meta["source"]["pairs"] != cfg["regional"]["pairs_sha256"]
            or not obs["changed"].all()
        ):
            raise ValueError("Incomplete or changed training collection")
        if base is not None and (
            any(meta[k] != base[k] for k in ("ids", "evidence", "source"))
            or not torch.equal(obs["truth"], samples[0]["truth"])
        ):
            raise ValueError("Different paired source")
        base = meta
        sources[name] = file_hash(folder / "hashes.json")
        classifiers[name] = meta["classifier"]
        samples.append(obs)
    if (
        classifiers["old"] != base["source"]["old"]
        or classifiers["target"] != cfg["classifier"]["sha256"]
    ):
        raise ValueError("Changed readouts")
    payload = fit_data(samples, s)
    tmp = root / "regression.pending"
    torch.save(payload, tmp)
    tmp.replace(root / "regression.pt")
    record(
        root / "fit.json",
        {
            "ids": base["ids"],
            "sources": sources,
            "evidence": base["evidence"],
            "classifier": classifiers,
            "pairs": cfg["regional"]["pairs_sha256"],
            "training": base["source"]["data"],
            "settings": parameters(s),
            "weights": file_hash(root / "regression.pt"),
            "scope": "old train pairs and two classifier readouts, no val/test",
        },
    )
    model, _, lock = load_benefit(cfg)
    print(lock["weights"], {k: list(getattr(model, k).shape) for k in VARIANTS})


if __name__ == "__main__":
    main()
