"""Measure a full gradient on validation or run a configured PGD+EOT evaluation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.adaptive import benchmark, evaluate
from advpur.research.agdm.resources import configuration, device_for_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=int, metavar="BATCH")
    parser.add_argument("--run", type=str)
    args = parser.parse_args()
    cfg, device = configuration(), device_for_run()
    if args.benchmark:
        benchmark(cfg, device, args.benchmark)
    elif args.run:
        run = cfg["agdm"]["adaptive"][args.run]
        evaluate(cfg, device, run["settings"], methods=run["methods"], count=run["count"], run_id=args.run)
    else:
        parser.error("Select --run or --benchmark")
