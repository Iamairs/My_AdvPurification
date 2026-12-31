"""Regenerate study plots. Examples also need the local rounded image cache."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm import plots
from advpur.research.agdm.resources import configuration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("figures", nargs="+", choices=["ranking", "fixed_effects", "examples", "trajectory",
                                                       "ordinary_paths", "adaptive", "noisy_state"])
    args = parser.parse_args()
    plots.configure()
    for name in args.figures:
        if name == "examples":
            cfg = configuration()
            for source in ("clean", "pgd"):
                chosen = plots.choose_examples(cfg, source)
                print(source, chosen)
                plots.examples(cfg, source, chosen)
        else:
            getattr(plots, name)()
