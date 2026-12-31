"""Evaluate existing fixed classifier attacks and the clean counterparts on one GPU."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.fixed import run
from advpur.research.agdm.resources import configuration, device_for_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--sources", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(configuration(), device_for_run(), **vars(args))
