"""Export tables only. No cache, images or checkpoints are copied to Git."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.report import training, summarize, summarize_eot, repeats
from advpur.research.agdm.resources import configuration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--fixed", type=int)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--adaptive", nargs="+")
    parser.add_argument("--repeats", type=int, nargs="+")
    args = parser.parse_args()
    cfg = configuration()
    if args.training:
        training(cfg)
    if args.fixed is not None:
        print("rows", len(summarize(cfg, repeat=args.fixed, methods=args.methods)))
    for run in args.adaptive or ():
        print(run, summarize_eot(cfg, run))
    if args.repeats:
        if not args.methods:
            parser.error("Select paired methods for repetition analysis")
        repeats(cfg, indices=args.repeats, methods=args.methods)
