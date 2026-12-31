"""Export paired results from a finished set of local evaluation caches. CPU only."""
import argparse
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[5]/"src"))
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as p, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["training", "pilot", "val", "test", "external", "select", "mechanism", "controls", "components", "regions", "transport", "fields"])
    parser.add_argument("--runs", nargs="+", help="List of method_level tags")
    parser.add_argument("--folder", help="Result subdirectory relative to this research topic")
    parser.add_argument("--ref", default="direct_120")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--level", type=int, default=120)
    args = parser.parse_args()
    cfg = p.configuration()
    opts = cfg["local_preconditioning"]
    if args.split == "training":
        report.archive_training(cfg, opts["train_methods"])
    elif args.split == "fields":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import fields
        fields.summarize(cfg)
    elif args.split == "transport":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import transport
        transport.summarize(cfg)
    elif args.split == "regions":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import regions
        regions.mstar(cfg)
    elif args.split == "components":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import components
        components.audit(cfg)
    elif args.split == "controls":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import mechanism
        mechanism.archive_controls(cfg)
    elif args.split == "mechanism":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import mechanism
        mechanism.compare(cfg)
    elif args.split == "select":
        from advpur.research.diffpure.mstar_linear.local_preconditioning import selection
        selection.lock(cfg)
    elif args.split == "external":
        report.external_summary(cfg, args.runs or ["raw", *report.ev.METHODS], args.level)
    else:
        names = args.runs or ["raw_120", *[v+"_120" for v in report.ev.METHODS]]
        runs = [(m, int(level)) for m, level in (name.rsplit("_", 1) for name in names)]
        folder = args.folder or args.split
        if Path(folder).name != folder or folder in ("", ".", ".."):
            parser.error("Use one subdirectory name")
        seed = args.seed or opts["test_seed" if args.split == "test" else "validation_seed"]
        report.summarize(cfg, args.split, runs, seed, folder, args.ref)
        from advpur.research.diffpure.mstar_linear.local_preconditioning import structure
        structure.cache_parts(cfg, args.split, runs, seed, folder)


if __name__ == "__main__":
    main()
