"""Run actual small training/evaluation jobs. Synthetic teacher fixtures are NOT SAR data.

Usage: python -X utf8 scripts/common/smoke_suite.py
All method artifacts remain in their respective namespaces; this script only
keeps a cross-method integration manifest under outputs/comparisons/smoke_suite.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from advpur.common.artifacts import atomic_json


def main():
    suite = ROOT / "outputs/comparisons/smoke_suite" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    suite.mkdir(parents=True)
    results = {"purpose": "integration only; no thesis accuracy claims", "jobs": {}}

    def job(label, method, task, overrides=None, extra=None):
        config = "configs/common/verify_smoke.yaml" if method == "shared" else f"configs/experiments/{method}/smoke.yaml"
        command = [sys.executable, "-X", "utf8", "run.py", task, "--config", config]
        for key, value in (overrides or {}).items():
            command.extend(["--set", key + "=" + json.dumps(value, ensure_ascii=False)])
        command += extra or []
        print("\n>>> " + label, flush=True)
        output = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        (suite / (label + ".log")).write_text(output.stdout + output.stderr, encoding="utf-8")
        print(output.stdout, end="", flush=True)
        if output.returncode:
            print(output.stderr, flush=True)
            results["failed_job"] = label
            atomic_json(suite / "suite.json", results)
            raise RuntimeError(f"Smoke task failed: {label}; see {suite}")
        prefix = "COMPARISON_DIR=" if task == "compare" else "RUN_DIR="
        path = Path(next(line[len(prefix):] for line in output.stdout.splitlines() if line.startswith(prefix)))
        results["jobs"][label] = str(path)
        atomic_json(suite / "suite.json", results)
        return path

    common = {"limits.train": 10, "limits.val": 10, "limits.test": 10}
    attack = [{"name": "pgd_ce_exact", "target": "defence", "gradient": "exact", "norm": "linf",
               "epsilon": 8/255, "step_size": 2/255, "steps": 1, "eot": 2, "restarts": 1,
               "random_start": True, "loss": "ce"}]
    eval_options = {**common, "attacks": attack, "evaluation.batch_size": 1}
    evaluations = [job("base_classifier_eval", "shared", "evaluate", eval_options)]
    dp = job("diffpure_train", "diffpure", "train_diffusion", common)
    dpe = job("diffpure_eval", "diffpure", "evaluate", {**eval_options, "diffusion.checkpoint": str(dp / "checkpoints/best.pt")})
    evaluations.append(dpe)
    job("diffpure_visualize", "diffpure", "visualize", {"visualization.source_run": str(dpe)})
    # Simulate interruption after five atomic batches without deleting anything.
    import shutil
    fixture = ROOT / "tmp/diffpure/evaluation_resume" / suite.name
    (fixture / "metrics/batches").mkdir(parents=True)
    shutil.copyfile(dpe / "metadata.json", fixture / "metadata.json")
    for batch in sorted((dpe / "metrics/batches").glob("*.pt"))[:5]:
        shutil.copyfile(batch, fixture / "metrics/batches" / batch.name)
    resumed_eval = job("diffpure_eval_resume", "diffpure", "evaluate", {**eval_options,
                       "diffusion.checkpoint": str(dp / "checkpoints/best.pt"), "evaluation.resume_from": str(fixture)})
    if (resumed_eval / "metrics/per_sample.csv").read_bytes() != (dpe / "metrics/per_sample.csv").read_bytes():
        raise AssertionError("Resumed evaluation predictions or perturbations differ from uninterrupted evaluation")
    results["evaluation_resume_exact_match"] = True
    job("diffpure_resume", "diffpure", "train_diffusion", {**common, "training.resume": str(dp / "checkpoints/last.pt"), "training.max_steps": 3})

    prior = job("rrpd_prior", "rrpd", "train_diffusion", common)
    rr = {**common, "diffusion.checkpoint": str(prior / "checkpoints/best.pt"), "rrpd.training_attack.steps": 1}
    adv = job("rrpd_expert_adversarial", "rrpd", "train_expert", rr, ["--role", "adversarial"])
    pur = job("rrpd_expert_purified", "rrpd", "train_expert", rr, ["--role", "purified"])
    job("rrpd_finetune", "rrpd", "finetune_dpm", {**rr, "training.max_steps": 1})
    joint = job("rrpd_joint", "rrpd", "train_joint", {**rr, "rrpd.joint.max_steps": 1, "rrpd.joint.save_every": 1, "rrpd.joint.validation_repeats": 1})
    job("rrpd_joint_resume", "rrpd", "train_joint", {**rr, "rrpd.joint.max_steps": 2,
        "rrpd.joint.save_every": 1, "rrpd.joint.validation_repeats": 1, "rrpd.joint.resume": str(joint / "checkpoints/last_joint.pt")})
    rre = job("rrpd_eval", "rrpd", "evaluate", {**eval_options,
              "diffusion.checkpoint": str(joint / "checkpoints/best_diffusion.pt"),
              **{"rrpd.experts." + role: str(joint / f"checkpoints/best_{role}.pt") for role in ("clean", "adversarial", "purified")}})
    evaluations.append(rre)
    job("rrpd_visualize", "rrpd", "visualize", {"visualization.source_run": str(rre)})

    # Deterministic, distinct external clean fixtures, explicitly synthetic.
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(20261103)
    for split in ("train", "val"):
        directory = ROOT / "tmp/sar_adp/teacher_fixture" / split
        directory.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            Image.fromarray(rng.integers(16, 240, (32, 32), dtype=np.uint8)).save(directory / f"synthetic_{i}.png")
    teacher = job("sar_adp_teacher", "sar_adp", "train_despeckler", {"sar_adp.teacher.type": "sar_cam"})
    sr = {**common, "sar_adp.teacher.type": "sar_cam", "sar_adp.teacher.checkpoint": str(teacher / "checkpoints/best.pt")}
    ref = job("sar_adp_references", "sar_adp", "build_references", sr)
    refpath = json.loads((ref / "metadata.json").read_text(encoding="utf-8"))["artifacts"]["references"]["path"]
    sr["sar_adp.references"] = refpath
    sarprior = job("sar_adp_prior", "sar_adp", "train_diffusion", sr)
    sarcls = job("sar_adp_classifier", "sar_adp", "train_augmented_classifier", sr)
    sare = job("sar_adp_eval", "sar_adp", "evaluate", {**sr, **eval_options,
              "diffusion.checkpoint": str(sarprior / "checkpoints/best.pt"), "classifier.checkpoint": str(sarcls / "checkpoints/best.pt")})
    evaluations.append(sare)
    job("sar_adp_visualize", "sar_adp", "visualize", {"visualization.source_run": str(sare)})
    command = [sys.executable, "-X", "utf8", "run.py", "compare", "--config", "configs/experiments/comparisons/smoke.yaml", "--runs", *map(str, evaluations)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    print(completed.stdout, end="", flush=True)
    results["comparison"] = next(line.split("=", 1)[1] for line in completed.stdout.splitlines() if line.startswith("COMPARISON_DIR="))
    results["status"] = "completed"
    atomic_json(suite / "suite.json", results)
    print(f"SMOKE_SUITE_DIR={suite}")


if __name__ == "__main__":
    main()
