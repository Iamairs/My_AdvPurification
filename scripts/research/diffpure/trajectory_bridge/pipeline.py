"""Run the requested experiment once in the foreground on the selected physical GPU."""
from __future__ import annotations

import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RESULTS = PROJECT/"docs/research/diffpure/trajectory_bridge/results"
LOCAL = PROJECT/"outputs/diffpure/diagnostics/trajectory_bridge_20261228"
PRIMARY = ("direct75", "bridge75", "roll75")
HISTORICAL = ("old_b0", "old_d0", "old_d1")


def queue(phase):
    if phase == "bands":
        import json
        level = json.loads((RESULTS/"test_plan.json").read_text(encoding="utf-8"))["chosen"]["level"]
        for split, t in (("test", level), ("detail", 20), ("single_test", 120), ("single_dev", 120)):
            suffix = "_single" if split.startswith("single_") else ""
            tags = [f"{g}_{t}{suffix}" for g in ("prior", *PRIMARY)]
            routes = ("clean", "pgd", "old") if split.endswith("dev") else ("clean", "res8_pgd", "res8_autoattack")
            yield ["margin_check", split, "--tags", *tags, "--routes", *routes]
    if phase == "detail":
        yield ["structure_control"]
    if phase == "branch":
        yield ["branch_probe"]
        yield ["single_path", "dev"]
    if phase == "single":
        yield ["single_path", "test"]
    if phase == "smoke":
        yield ["train_bridge", "--level", "120", "--groups", "bridge75", "roll75", "--smoke"]
        yield ["evaluate", "--level", "20", "--groups", "prior", "--smoke", "--routes", "clean", "pgd"]
    if phase == "archive":
        yield ["evaluate", "--level", "180", "--groups", "prior"]
        for sampler in ("ddim", "sde"):
            yield ["evaluate", "--level", "120", "--groups", *HISTORICAL, "--sampler", sampler]
            yield ["pair_tables", "dev"]
    if phase in ("20", "40", "120"):
        groups = list(PRIMARY)
        if phase == "120":
            groups += ["clean", "direct", "bridge"]
        yield ["train_bridge", "--level", phase, "--groups", *groups]
        yield ["evaluate", "--level", phase, "--groups", "prior", *groups]
        yield ["pair_tables", "dev"]
    if phase == "test":
        import json
        plan = json.loads((RESULTS/"test_plan.json").read_text(encoding="utf-8"))
        for run, settings in plan["groups"].items():
            group, level = run.rsplit("_", 1)
            for key, sources in (("main", ["clean", "res8_pgd", "res8_autoattack"]),
                                 ("transfer", [f"{m}8_{a}" for m in ("mob", "vit", "swin", "vgg")
                                               for a in ("pgd", "autoattack")])):
                if settings[key]:
                    yield ["evaluate", "--split", "test", "--level", level, "--groups", group,
                           "--routes", *sources, "--methods", *settings[key]["methods"],
                           *(["--late"] if settings[key]["late"] else [])]
                    yield ["pair_tables", "test"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="+", choices=("smoke", "archive", "20", "40", "120", "test", "branch",
                                                      "single", "detail", "bands"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    gpu = env.get("CUDA_VISIBLE_DEVICES", "")
    if not args.dry_run and (not gpu.startswith("GPU-") or "," in gpu):
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to just one physical UUID")
    env.update(PYTHONUTF8="1", PYTHONPATH=str(PROJECT/"src")+os.pathsep+env.get("PYTHONPATH", ""),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="3", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_THREADING_LAYER="SEQUENTIAL")
    if not args.dry_run:
        LOCAL.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    logfile = LOCAL/f"queue_{datetime.datetime.now():%Y%m%d_%H%M%S}.log"

    def log(message):
        line = f"{datetime.datetime.now():%F %T} {message}"
        print(line, flush=True)
        if not args.dry_run:
            with logfile.open("a", encoding="utf-8") as file:
                file.write(line+"\n")

    log(f"uuid={gpu} cache={env.get('ADVPUR_TRAJECTORY_CACHE', LOCAL/'cache')}")
    for phase in args.phases:
        for script, *options in queue(phase):
            log(f"{phase} start {script} {' '.join(options)}")
            if args.dry_run:
                continue
            command = [sys.executable, "-X", "utf8", "-u", str(HERE/(script+".py")), *options]
            with subprocess.Popen(command, cwd=PROJECT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as job:
                for line in job.stdout:
                    log(line.rstrip())
                code = job.wait()
            if code:
                log(f"failed {script} exit={code}")
                raise SystemExit(code)
            log(f"finished {script} elapsed={time.monotonic()-start:.1f}")
    log("complete")


if __name__ == "__main__":
    main()
