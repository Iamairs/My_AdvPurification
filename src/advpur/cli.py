from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


TASKS = ["verify_resources", "train_classifier", "train_diffusion", "train_expert", "finetune_dpm", "train_joint", "build_expert_data",
         "build_references", "train_despeckler", "train_augmented_classifier", "train_sgcif", "evaluate", "visualize", "compare", "index", "doctor"]


def main(default_task=None, expected_method=None):
    parser = argparse.ArgumentParser(description="SAR 对抗净化复现工程；配置和路径相对项目根目录")
    parser.add_argument("task", choices=TASKS, nargs="?" if default_task else None, default=default_task)
    parser.add_argument("--config", help="YAML experiment configuration")
    parser.add_argument('--overlay', action='append', default=[], help='Dataset/classifier/protocol YAML override; repeatable')
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--role", choices=["clean", "adversarial", "purified"])
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args()
    if args.task == "doctor":
        import importlib.metadata
        import torch
        packages = {}
        for name in ["torch", "torchvision", "numpy", "PyYAML", "Pillow", "scipy", "blobfile", "torchsde", "timm", "ml-collections", "pytest"]:
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        print(json.dumps({"python": sys.executable, "versions": packages, "cuda_available": torch.cuda.is_available(),
                          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, ensure_ascii=False, indent=2))
        return
    if not args.config:
        parser.error("--config is required")
    from .common.config import load_config, resolve_path
    config = load_config(args.config, args.set, overlays=args.overlay)
    if expected_method and config["method"] != expected_method:
        parser.error(f"This script belongs to {expected_method}, got {config['method']}")
    if args.print_config:
        import yaml
        print(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        return
    from .common.artifacts import Run, seed_everything, choose_device
    from .common.artifacts.run import rebuild_indexes
    if args.task == "index":
        rebuild_indexes(resolve_path(config["paths"]["outputs"]))
        return
    if args.task == "compare":
        from .comparisons.report import compare
        return compare(config, args.runs)
    import torch
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    if args.task == 'evaluate':
        from .common.evaluation.arithmetic import prepare_environment
        prepare_environment(config.get('evaluation',{}).get('arithmetic','default'))
    seed_everything(int(config["seed"]))
    device = choose_device(config.get("device", "auto"))
    allowed = {
        "shared": {"verify_resources", "train_classifier", "evaluate"},
        "diffpure": {"train_diffusion", "evaluate", "visualize"},
        "rrpd": {"train_diffusion", "train_expert", "finetune_dpm", "train_joint", "build_expert_data", "evaluate", "visualize"},
        "sar_adp": {"train_diffusion", "build_references", "train_despeckler", "train_augmented_classifier", "evaluate", "visualize"},
        "sgcif_vae": {"train_sgcif", "evaluate", "visualize"},
        "sgid": {"train_diffusion", "evaluate", "visualize"},
        "dilca": {"train_diffusion", "evaluate", "visualize"},
    }
    if args.task not in allowed[config["method"]]:
        parser.error(f"Task {args.task} is not defined for {config['method']}")
    if args.task == "train_expert" and args.role is None:
        parser.error("train_expert requires --role")
    task_name = "train_expert_" + args.role if args.task == "train_expert" else args.task
    if args.task == "evaluate" and config.get("experiment_mode") == "purification_module":
        task_name = "evaluate_module"
    try:
        with Run(config, task_name) as run:
            run.record("device", str(device))
            if args.task == "verify_resources":
                from .common.resources.verify import verify_resources
                verify_resources(config, run, device)
            elif args.task == "evaluate":
                from .common.evaluation.evaluate import evaluate
                evaluate(config, run, device)
            elif args.task == "visualize":
                from .common.evaluation.visualize import visualize
                visualize(config, run)
            elif args.task == "train_diffusion":
                if config["method"] == "diffpure":
                    from .methods.diffpure.train import train
                elif config["method"] == "rrpd":
                    from .methods.rrpd.train import train_prior as train
                elif config["method"] in {"sgid", "dilca"}:
                    from .common.training.paired_restoration import train
                else:
                    from .methods.sar_adp.train import train_prior as train
                train(config, run, device)
            elif args.task in {"train_expert", "train_augmented_classifier", "train_classifier"}:
                from .common.training.classifier import train_classifier
                train_classifier(config, run, device, 'base' if args.task == 'train_classifier' else args.role if args.task == "train_expert" else "augmented")
            elif args.task == "finetune_dpm":
                from .methods.rrpd.train import finetune_dpm
                finetune_dpm(config, run, device)
            elif args.task == "train_joint":
                from .methods.rrpd.joint import train_joint
                train_joint(config, run, device)
            elif args.task == "build_expert_data":
                from .methods.rrpd.datasets import build_expert_data
                build_expert_data(config, run, device)
            elif args.task == "build_references":
                from .methods.sar_adp.references import build_references
                build_references(config, run, device)
            elif args.task == "train_despeckler":
                from .methods.sar_adp.teacher_training import train_teacher
                train_teacher(config, run, device)
            elif args.task == 'train_sgcif':
                from .methods.sgcif_vae.train import train
                train(config, run, device)
    finally:
        rebuild_indexes(resolve_path(config["paths"]["outputs"]))


if __name__ == "__main__":
    main()
