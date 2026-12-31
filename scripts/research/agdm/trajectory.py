"""Diagnose guidance using the actual reverse chain and ground truth offline only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.resources import configuration, paired_device
from advpur.research.agdm.trajectory import run


if __name__ == "__main__":
    run(configuration(), paired_device())
