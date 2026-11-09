"""Train the configured baseline classifier on train/val only."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from advpur.cli import main

if __name__ == '__main__':
    main(default_task='train_classifier', expected_method='shared')
