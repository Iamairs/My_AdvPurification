"""Regenerate the level sweep from local runs or verify the committed archive without weights."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.research.diffpure.cifar10_readout.levels import report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        from advpur.research.diffpure.cifar10_readout.levels import fit
        report.save(report.extract(fit.root(fit.config())/"evaluation"))
    data = report.verify()
    print("Verified", {k: len(v) for k, v in data.items()})
    for row in data["cross_fit"]:
        print(row["method"], row["for_fold0"], row["for_fold1"], row["clean"], row["mean"])
