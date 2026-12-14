"""Sequential, resumable execution of the seven-group MSTAR first round."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from advpur.common.artifacts import atomic_json
from advpur.common.config import resolve_path

CONFIGS = {
    "sgid_full": "sgid/mstar_paired.yaml",
    "dilca_full": "dilca/mstar_paired.yaml",
    "sgid_low": "sgid/mstar_low_frequency.yaml",
    "sgid_high": "sgid/mstar_high_frequency.yaml",
    "dilca_no_contrast": "dilca/mstar_without_contrast.yaml",
}


def metadata(path):
    return json.loads((resolve_path(path) / "metadata.json").read_text(encoding="utf-8"))


def execute(args):
    destination = resolve_path(args.state)
    destination.parent.mkdir(parents=True, exist_ok=True)
    identity = {key: getattr(args, key) for key in
                ("device", "classifier", "pairs", "attack_cache", "diffpure_checkpoint")}
    state = (json.loads(destination.read_text(encoding="utf-8")) if destination.exists()
             else {"resources": identity, "jobs": {}})
    if state["resources"] != identity:
        raise ValueError("Queue resources changed; use a separate state file")
    for adoption in args.adopt:
        key, value = adoption.split("=", 1)
        path = str(resolve_path(value))
        if key in state["jobs"] and state["jobs"][key] != path:
            raise ValueError(f"Conflicting adoption: {key}")
        state["jobs"][key] = path

    def save(status, **details):
        state.update(status=status, updated_at=datetime.now(timezone.utc).isoformat(), **details)
        atomic_json(destination, state)

    common = ["--set", f"device={args.device}", "--set", f"paths.base_classifier={args.classifier}"]

    def command(task, config, extra=()):
        return [sys.executable, "-X", "utf8", "run.py", task, "--config",
                f"configs/experiments/{config}", *common, *extra]

    def job(key, cmd, method, task):
        save("running", active_job=key)
        if key not in state["jobs"]:
            print(f"START {key}", flush=True)
            # One child at a time. The queue never terminates other processes.
            with (destination.parent / f"{key}.log").open("a", encoding="utf-8") as log:
                with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8") as process:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        if line.startswith("RUN_DIR="):
                            state["jobs"][key] = line.strip().split("=", 1)[1]
                            save("running")
                            print(line.strip(), flush=True)
                    code = process.wait()
            if code:
                raise RuntimeError(f"{key} exited with {code}; see {key}.log")
            if key not in state["jobs"]:
                raise RuntimeError(f"{key} did not emit RUN_DIR")
        path = resolve_path(state["jobs"][key])
        while True:
            meta = metadata(path)
            if (meta["method"], meta["task"], meta["profile"]) != (method, task, "benchmark"):
                raise ValueError(f"Unexpected adopted run identity: {key}")
            if meta["artifacts"].get("device") != args.device or meta["seed"] != 20261114:
                raise ValueError(f"Unexpected adopted run device/seed: {key}")
            if meta["status"] == "completed":
                break
            if meta["status"] != "running":
                raise RuntimeError(f"{key} has status {meta['status']}")
            log = path / "logs/metrics.jsonl"
            if time.time() - (log if log.exists() else path / "metadata.json").stat().st_mtime > 1800:
                raise RuntimeError(f"{key} has not written progress for 30 minutes")
            print(f"WAIT {key}: {path.name}", flush=True)
            save("running")
            time.sleep(30)
        print(f"DONE {key}: {path}", flush=True)
        save("running")
        return path

    try:
        baseline = job("no_defense_eval", command("evaluate", "paired_purification/mstar_no_defense.yaml",
                       ["--set", f"evaluation.standard_mstar_attack_run={args.attack_cache}"]),
                       "shared", "evaluate_module")
        evaluations = [baseline]
        for name, config in CONFIGS.items():
            method = name.split("_", 1)[0]
            train = job(name + "_train", command("train_diffusion", config,
                        ["--set", f"training.adversarial_pairs={args.pairs}"]), method, "train_diffusion")
            result = metadata(train)["artifacts"]["training_result"]
            if result["steps"] != 10000:
                raise ValueError(f"{name} has not completed the required 10,000 updates")
            evaluations.append(job(name + "_eval", command("evaluate", config,
                ["--set", f"diffusion.checkpoint={(train / 'checkpoints/best.pt').as_posix()}",
                 "--set", f"evaluation.standard_mstar_attack_run={args.attack_cache}"]), method, "evaluate_module"))
        evaluations.append(job("diffpure_eval", command("evaluate", "paired_purification/mstar_diffpure_reference.yaml",
            ["--set", f"diffusion.checkpoint={args.diffpure_checkpoint}", "--set",
             f"evaluation.standard_mstar_attack_run={args.attack_cache}"]), "diffpure", "evaluate_module"))
        comparison = command("compare", "paired_purification/mstar_no_defense.yaml",
                             ["--set", "comparison.suite=paired_purification", "--runs", *map(str, evaluations)])
        subprocess.run(comparison, cwd=ROOT, check=True)
        summaries = {path.name: {"path": str(path), "summary": metadata(path)["artifacts"]["summary"]}
                     for path in evaluations}
        atomic_json(destination.parent / "summaries.json", summaries)
        save("completed", active_job=None)
    except Exception as exc:
        save("failed", error=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--attack-cache", required=True)
    parser.add_argument("--diffpure-checkpoint", required=True)
    parser.add_argument("--adopt", action="append", default=[], metavar="JOB=RUN")
    execute(parser.parse_args())
