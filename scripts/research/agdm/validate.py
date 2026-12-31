"""Lock the MSTAR adaptation on validation images before test evaluation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.resources import configuration, device_for_run
from advpur.research.agdm.validation import validate


if __name__ == "__main__":
    validate(configuration(), device_for_run())
