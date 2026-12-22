"""Fit paired and clean-only feature statistics using old training data exclusively."""

import time

import torch
from adaptive_protocol import read
from study import record
from train import config
from train_suspicion import load_split

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.drift import FeatureDrift, Moments, stages


def setup(cfg):
    r = cfg["drift"]
    root = resolve_path(r["output"])
    root.mkdir(parents=True, exist_ok=True)
    return r, root


def load_drift(cfg, device="cuda"):
    r, root = setup(cfg)
    meta = read(root / "fit.json")
    model = FeatureDrift()
    digest = file_hash(root / "drift.pt")
    if (
        meta["model"] != digest
        or meta["classifier"] != cfg["classifier"]["sha256"]
        or meta["pairs"] != cfg["regional"]["pairs_sha256"]
        or meta["ridge"] != r["ridge"]
        or len(meta["ids"]) != 2334
        or meta["train"]["split"] != "train"
    ):
        raise ValueError("Different calibration data or settings")
    model.load_state_dict(
        torch.load(root / "drift.pt", weights_only=True, map_location="cpu")
    )
    return model.eval().requires_grad_(False).to(device), digest


@torch.no_grad()
def main():
    cfg = config()
    r, root = setup(cfg)
    x, delta, ids, train = load_split(cfg, "train")
    clf, info = load_classifier(
        cfg["paths"]["base_classifier"], "cuda", expected_classes=train["classes"]
    )
    if (
        info["sha256"] != cfg["classifier"]["sha256"]
        or len(ids) != 2334
        or len(set(ids)) != 2334
        or train["split"] != "train"
    ):
        raise ValueError("Training resources changed")
    if (root / "fit.json").exists():
        load_drift(cfg)
        if read(root / "fit.json")["train"] != train:
            raise ValueError("Unexpected training data")
        print("Existing feature statistics verified")
        return
    batch = r["batch"]
    clean, mixed = [], []
    start = time.monotonic()
    for i in range(0, len(ids), batch):
        sl = slice(i, i + batch)
        u = stages(clf, x[sl])
        v = stages(clf, x[sl] + delta[sl])
        if not clean:
            for key in (clean, mixed):
                key.extend(Moments(a.size(1), x.device) for a in u)
        for j, (a, b) in enumerate(zip(u, v, strict=True)):
            clean[j].add(a, a)
            mixed[j].add(a, a)
            mixed[j].add(b, a)
        if i % (10 * batch) == 0:
            torch.cuda.synchronize()
            print(i, round(time.monotonic() - start, 2), flush=True)
    model = FeatureDrift()
    for head, obs, natural in zip(model.heads, mixed, clean, strict=True):
        head.fit(obs, natural, r["ridge"])
    tmp = root / "drift.pending"
    torch.save(model.state_dict(), tmp)
    tmp.replace(root / "drift.pt")
    record(
        root / "fit.json",
        {
            "classifier": info["sha256"],
            "ids": list(ids),
            "train": train,
            "pairs": cfg["regional"]["pairs_sha256"],
            "ridge": r["ridge"],
            "batch": batch,
            "count_clean": [s.count for s in clean],
            "count_mixed": [s.count for s in mixed],
            "model": file_hash(root / "drift.pt"),
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
            "scope": "training only",
        },
    )
    loaded, digest = load_drift(cfg)
    chk = loaded(v)
    if not all(a.isfinite().all() for a in chk.values()):
        raise ValueError("Invalid predictor output")
    print(
        digest, [t.count for t in clean], round(time.monotonic() - start, 2), flush=True
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
