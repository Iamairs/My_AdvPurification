"""Validation diagnostic only. No oracle references are used in the main experiments."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.resources import configuration, paired_device
from advpur.research.agdm.intervention import run


if __name__ == "__main__":
    run(configuration(), paired_device())
