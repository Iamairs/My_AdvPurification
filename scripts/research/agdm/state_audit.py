"""Compare deterministic forward drift and genuinely noisy states on CPU only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.research.agdm.resources import configuration
from advpur.research.agdm.state_audit import run


if __name__ == "__main__":
    run(configuration())
