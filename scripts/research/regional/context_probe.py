"""Evaluate which identities are predictable from disjoint, equal-size SAR regions."""

import numpy as np
import pandas as pd
import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.research.regional.context import describe, fit, patches, predict


def setup(cfg):
    s = cfg["context"]
    root = resolve_path(s["output"])
    root.mkdir(exist_ok=True, parents=True)
    _, base = adaptive_setup(cfg)
    primary = base / "primary"
    meta = read(primary / "protocol.json")
    sums = (primary / "summary/SHA256SUMS").read_text(encoding="utf8").splitlines()
    if f"{file_hash(primary / 'protocol.json')}  protocol.json" not in sums:
        raise ValueError("Unverified chip ordering")
    return s, root, primary, meta


def load(cfg, split, original):
    ds = make_dataset(cfg, split)
    info = dataset_fingerprint(ds)
    if (
        info["classes"] != original["data"]["classes"]
        or info["manifest_sha256"] != original["data"]["manifest_sha256"]
        or (split == "test" and info != original["data"])
    ):
        raise ValueError("Different conversion or split")
    where = {r["output"]: i for i, r in enumerate(ds.records)}
    ids = original["ids"] if split == "test" else list(where)
    ordered = [where[key] for key in ids]
    chips, labels, names = zip(*(ds[i] for i in ordered), strict=True)
    if (
        list(names) != ids
        or len(ids) != {"train": 2334, "val": 413, "test": 2225}[split]
    ):
        raise ValueError("Unexpected cohort")
    rows = pd.DataFrame([ds.records[i] for i in ordered])
    rows["size"] = rows.rows.astype(str) + "x" + rows.cols.astype(str)
    details = rows[
        ["output", "class", "target_serial", "depression_degrees", "size"]
    ].copy()
    details.columns = ["sample", "class", "serial", "angle", "size"]
    details["label"] = labels
    if not np.array_equal(details["class"], np.asarray(ds.classes)[details.label]):
        raise ValueError("Class identity mismatch")
    return torch.stack(chips), details, info


def tasks(table):
    groups = sorted(table["size"].unique())
    if len(groups) != 6 or table.groupby("label")["size"].nunique().max() != 1:
        raise ValueError("Changed acquisition groups")
    keep = torch.from_numpy(table["size"].eq("128x128").to_numpy(copy=True))
    labels = torch.as_tensor(table.label.to_numpy(copy=True))
    native = labels[keep].unique(sorted=True)
    if len(native) != 4:
        raise ValueError("Expected four vehicle classes without image resizing")
    mask = torch.ones(len(table), dtype=torch.bool)
    return {
        "ten": (mask, labels),
        "native": (keep, torch.searchsorted(native, labels[keep])),
        "size": (mask, torch.tensor([groups.index(v) for v in table["size"]])),
    }


def extract(x, k):
    features = {}
    for block in x.split(128):
        for region, p in patches(block, k).items():
            for key, v in describe(p).items():
                features.setdefault((region, key), []).append(v)
    return {key: torch.cat(v) for key, v in features.items()}


def measure(x, table, params, split, view, method, s):
    examples = []
    targets = tasks(table)
    for (region, feature), vals in extract(x, s["patch"]).items():
        for task, (keep, y) in targets.items():
            name = f"{region}_{feature}_{task}"
            if split == "train":
                params[name] = fit(vals[keep], y, s["penalty"])
            pred = predict(vals[keep], params[name])
            obs = table[keep.numpy()][["sample", "class", "size"]].copy()
            obs = obs.assign(
                split=split,
                view=view,
                method=method,
                region=region,
                feature=feature,
                task=task,
                label=y.numpy(),
                pred=pred.numpy(),
                correct=(pred == y).long().numpy(),
            )
            examples.append(obs)
    print(split, view, method, flush=True)
    return pd.concat(examples, ignore_index=True)


def archive(path):
    files = [f for f in sorted(path.iterdir()) if f.suffix in (".pt", ".csv", ".json")]
    (path / "SHA256SUMS").write_text(
        "".join(f"{file_hash(f)}  {f.name}\n" for f in files), encoding="utf8"
    )


def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root, primary, meta = setup(cfg)
    dest = root / "probe"
    dest.mkdir(exist_ok=True)
    protocol = {
        "cfg": cfg,
        "data": {},
        "seed": s["seed"],
        "primary": file_hash(primary / "protocol.json"),
        "scope": "offline equal-area linear context probes only",
    }
    tables, observations, ids, params = [], [], set(), {}
    for split in ("train", "val", "test"):
        x, table, info = load(cfg, split, meta)
        if ids.intersection(table["sample"]):
            raise ValueError("Overlapping splits")
        ids.update(table["sample"])
        tables.append(table.assign(split=split))
        protocol["data"][split] = info
        if split != "train":
            params = torch.load(
                dest / "parameters.pt", weights_only=True, map_location="cpu"
            )
        frame = measure(x, table, params, split, "clean", "input", s)
        if split == "train":
            torch.save(params, dest / "parameters.pt")
        observations.append(frame)
    groups = pd.concat(tables, ignore_index=True)
    if groups.groupby("class")[["size", "serial"]].nunique().max().max() != 1:
        raise ValueError("Original shape or serial differs between splits")
    groups.groupby(["split", "class", "size", "serial", "angle"]).size().to_csv(
        dest / "population.csv"
    )
    for name in s["source"]:
        for view in meta["views"]:
            file = existing_image(primary, s["seed"], view, name)
            if file is None:
                raise ValueError("Missing validated outputs")
            x = torch.from_numpy(np.load(file, allow_pickle=False))
            observations.append(measure(x, table, params, "test", view, name, s))
    protocol["arrays"] = file_hash(primary / f"images_{s['seed']}/manifest.json")
    record(dest / "protocol.json", protocol)
    df = pd.concat(observations, ignore_index=True)
    cols = ["split", "view", "method", "region", "feature", "task"]
    if df.duplicated([*cols, "sample"]).any():
        raise ValueError("Duplicate probe observations")
    totals = df.groupby(cols).correct.agg(["sum", "size", "mean"])
    totals["balanced"] = (
        df.groupby([*cols, "label"]).correct.mean().groupby(cols).mean()
    )
    totals.to_csv(dest / "summary.csv")
    df.groupby([*cols, "class"]).correct.mean().to_csv(dest / "classes.csv")
    df.to_csv(dest / "pred.csv", index=False)
    orig = totals.reset_index().query("method=='input'")
    print(
        orig.pivot(index=["split", "region", "feature"], columns="task", values="mean")
        .round(4)
        .to_string()
    )
    archive(dest)


if __name__ == "__main__":
    main()
