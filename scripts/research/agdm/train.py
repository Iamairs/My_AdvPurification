"""Train the robust MSTAR auxiliary network without accessing any test images."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.resources import configuration, device_for_run
from advpur.research.agdm.trades import train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(configuration(), device_for_run(), smoke=args.smoke)
