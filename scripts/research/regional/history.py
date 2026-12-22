"""Read historical VP records using exactly the current IDs and attacked inputs."""

import pandas as pd
from adaptive_protocol import read
from adaptive_screen import setup
from adaptive_stats import paired
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def main():
    cfg = config()
    _, base = setup(cfg)
    path = (
        resolve_path(
            cfg.get("historical_vp", "outputs/diffpure/research_bridge_vpsde_20261207")
        )
        / "pipeline.json"
    )
    older = read(path)
    meta = read(base / "primary/protocol.json")
    p = older["protocol"]
    if (
        older["status"] != "completed"
        or p["sampler"] != "sde"
        or p["noise_steps"] != 120
        or p["batch_size"] != 32
        or p["seed"] != 20261114
        or p["prediction_repeats"] != 1
        or p["count"] != 2425
        or p["test_cache"] != meta["cache"]["path"]
    ):
        raise ValueError("Historical protocol differs")
    out = base / "history"
    out.mkdir(exist_ok=True)
    labels = (
        pd.read_csv(base / "primary/pred_8741.csv", usecols=["sample", "label"])
        .drop_duplicates()
        .set_index("sample")
        .label.loc[meta["ids"]]
    )
    blocks = []
    fingerprint = {
        "pipeline": file_hash(path),
        "primary": file_hash(base / "primary/protocol.json"),
        "old_commit": older["source_commit"],
        "original_n": p["count"],
        "selected_n": len(labels),
        "seed": p["seed"],
        "rows": {},
    }
    for method in ["ordinary", "bridge", "bridge_asc", "direct_pairs"]:
        source = older["results"][method]
        root = resolve_path(source["run"])
        artifacts = read(root / "metadata.json")["artifacts"]
        model = artifacts["models"]
        table = root / "metrics/per_sample.csv"
        if (
            artifacts["saved_transfer_source"] != meta["cache"]
            or artifacts["data"] != meta["data"]
            or model["classifier"]["sha256"] != meta["classifier"]
            or model["diffusion"]["sha256"] != older["checkpoints"][method]["sha256"]
            or file_hash(table) != source["per_sample_sha256"]
        ):
            raise ValueError("Data, models or predictions changed")
        df = pd.read_csv(table).set_index("sample_id")
        expected = df.loc[labels.index]
        keys = ["clean"] + [item["name"] for item in p["attacks"]]
        values = df[[k + "_correct" for k in keys]].astype(int)
        if (
            len(df) != 2425
            or not df.index.is_unique
            or not (expected.label == labels).all()
            or not (values.min(axis=1) == df.all_attacks_correct).all()
            or any(
                (df[k + "_correct"] != (df[k + "_prediction"] == df.label)).any()
                for k in keys
            )
        ):
            raise ValueError("Incompatible labels or per-chip predictions")
        values.columns = ["clean", "pgd", "autoattack"]
        values["all"] = values.min(axis=1)
        values.index.name = "sample"
        blocks.append(
            values.loc[meta["ids"]].assign(method=method, seed=p["seed"]).reset_index()
        )
        fingerprint["rows"][method] = {
            "weights": model["diffusion"]["sha256"],
            "table": file_hash(table),
            "calls": model["purification_nfe"],
        }
    result = pd.concat(blocks, ignore_index=True).set_index(
        ["method", "seed", "sample"]
    )
    counts = result.groupby("method").sum()
    counts["n"] = len(labels)
    counts.to_csv(out / "counts.csv")
    scores = 100 * result.groupby("method").mean()
    scores.to_csv(out / "accuracy.csv")
    pairs = [
        ("bridge", "ordinary"),
        ("bridge_asc", "bridge"),
        ("direct_pairs", "bridge"),
    ]
    angles = pd.read_csv(base / "azimuths.csv", index_col="sample")
    paired(result, pairs, angles).to_csv(out / "paired.csv", index=False)
    record(out / "provenance.json", fingerprint)
    print(counts.to_string())
    print(scores.round(2).to_string())


if __name__ == "__main__":
    main()
