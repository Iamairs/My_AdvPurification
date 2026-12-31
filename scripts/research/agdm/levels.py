"""Match the DDPM and AGDM level to the existing 120-step DiffPure benchmark."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.levels import run
from advpur.research.agdm.resources import configuration, paired_device


if __name__ == "__main__":
    run(configuration(), paired_device(), 120)
