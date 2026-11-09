"""Checkout entry point; installation with `pip install -e .` is optional."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from advpur.cli import main

if __name__ == "__main__":
    main()
