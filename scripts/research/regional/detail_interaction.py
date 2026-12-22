"""Contrasts for all eight H/S/A combinations with identical observed output RMS."""

import numpy as np
import pandas as pd
from adaptive_protocol import read
from context_probe import archive
from factorial import interval_table
from train import config
from vp_select import check_files

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def load(root):
    meta = read(root / "protocol.json")
    files = [f"pred_{seed}.csv" for seed in meta["seeds"]]
    check_files(root, ["protocol.json", *files])
    df = pd.concat([pd.read_csv(root / k) for k in files], ignore_index=True)
    if (
        df.abs_error.max() > 2.0e-5
        or df.duplicated(["sample", "view", "method", "seed"]).any()
    ):
        raise ValueError("Invalid source observations")
    return meta, df


def main():
    cfg = config()
    s = cfg["detail"]
    if s["stage"] != "primary":
        raise ValueError("This is a post hoc comparison of primary results")
    path = resolve_path(s["output"]) / s["parent"] / "primary"
    prev = resolve_path(s["reference"]) / s["parent"] / "primary"
    meta, df = load(path)
    old, a = load(prev)
    if any(
        meta[k] != old[k]
        for k in [
            "seeds",
            "parent_protocol",
            "classifier",
            "net",
            "cache",
            "views",
            "ids",
        ]
    ) or meta["seeds"] != [8741, 8742, 8743]:
        raise ValueError("Different inputs or noise")
    shared = sorted(set(df.method) & set(a.method))
    if not {"anchor", "uniform", "local", "scatter", "joint", "focus"}.issubset(shared):
        raise ValueError("Missing anchor controls")

    def common(frame):
        return (
            frame[frame.method.isin(shared)]
            .sort_values(["sample", "view", "method", "seed"])
            .reset_index(drop=True)
        )

    pd.testing.assert_frame_equal(common(df), common(a), check_exact=True)
    base = resolve_path(cfg["adaptive"]["output"])
    az = pd.read_csv(base / "azimuths.csv", index_col="sample").loc[meta["ids"]]
    if len(az) != 2225 or not np.array_equal(
        az["class"], az.index.str.split("/").str[1]
    ):
        raise ValueError("Unexpected cohort")
    out = path / "interaction"
    out.mkdir(exist_ok=True)
    comparisons = {
        "S_A": ["uniform", "scatter", "local", "joint"],
        "S_A_given_H": ["h", "focus", "h_local", "h_joint"],
        "H_S": ["uniform", "h", "scatter", "focus"],
        "H_S_given_A": ["local", "h_local", "joint", "h_joint"],
        "H_A": ["uniform", "h", "local", "h_local"],
        "H_A_given_S": ["scatter", "focus", "joint", "h_joint"],
    }
    tables = [
        interval_table(name, df, meta, cells, az) for name, cells in comparisons.items()
    ]
    effects = pd.concat(tables, ignore_index=True)
    effects.to_csv(out / "effects.csv", index=False)
    print("Exactly reproduced observations", len(common(df)), flush=True)
    print(
        effects[(effects.metric == "all") & (effects.effect == "interaction")]
        .round(3)
        .to_string(index=False)
    )
    (out / "sources.csv").write_text(
        "source,sha256\n"
        + "".join(
            f"{p.relative_to(base.parent)},{file_hash(p)}\n"
            for p in [path / "SHA256SUMS", prev / "SHA256SUMS", base / "azimuths.csv"]
        ),
        encoding="utf8",
    )
    archive(out)


if __name__ == "__main__":
    main()
