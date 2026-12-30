"""Rebuild the CIFAR report locally, or check the committed results without any checkpoints."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.research.diffpure.cifar10_readout import report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="Read local evaluation files and publish tables")
    if parser.parse_args().export:
        report.export()
    else:
        report.verify()
