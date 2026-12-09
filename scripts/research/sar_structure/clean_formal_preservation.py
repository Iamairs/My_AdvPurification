"""Continue clean-input preservation from screening through locked test."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from advpur.research.sar_structure.clean_formal_study import main

if __name__ == "__main__":
    main()
