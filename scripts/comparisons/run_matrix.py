from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from advpur.comparisons.matrix import execute_matrix

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sequential configured experiment matrix; dry-run does not download or train')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--continue-on-error', action='store_true')
    args = parser.parse_args()
    execute_matrix(args.config, dry_run=args.dry_run, continue_on_error=args.continue_on_error)
