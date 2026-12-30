"""Recompute matched counts and uncertainty. CPU only, requires the local compact decision records."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.cross_attack import analysis, checks, consistency


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    phases = ("first",) if args.first_only else analysis.ALL
    cfg = resources.configuration()
    study = analysis.Study(cfg,phases)
    if args.first_only:
        # Keep the full tracked tables intact if only the first block is being recounted.
        analysis.p.TABLES = analysis.p.folder(cfg)/"first_only_tables"
    analysis.export(study)
    if not args.first_only:
        checks.run(cfg)
        if (analysis.p.TABLES/"supplement.json").exists():
            consistency.run(cfg)
