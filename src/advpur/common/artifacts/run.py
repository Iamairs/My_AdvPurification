from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import torch
import yaml

from ..config import ROOT, resolve_path


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False)
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 0):
        try:
            os.replace(temp, path)
            return
        except PermissionError as error:
            # Windows readers and file scanners can briefly deny an atomic replace.
            if not delay or getattr(error, 'winerror', None) not in {5, 32, 33}:
                raise
            time.sleep(delay)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def choose_device(value: str = "auto") -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use the documented cv_env or select cpu")
    return device


class Tee:
    def __init__(self, original, stream):
        self.original, self.stream = original, stream

    def write(self, text):
        self.original.write(text)
        self.stream.write(text)
        self.flush()

    def flush(self):
        self.original.flush()
        self.stream.flush()

    def isatty(self):
        return False


class Run:
    """One append-only experiment. A unique JSON index record avoids concurrent CSV writes."""
    def __init__(self, config: dict, task: str):
        self.config = config
        self.task = task
        self.output_root = resolve_path(config["paths"]["outputs"])
        now = datetime.now().astimezone()
        self.id = f"{config['profile']}__s{config['seed']}__{now:%H%M%S}_{uuid.uuid4().hex[:8]}"
        self.path = self.output_root / config["method"] / config["dataset"]["name"] / config["classifier"]["name"] / task / now.strftime("%Y-%m-%d") / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        for part in ("logs", "metrics", "samples", "checkpoints"):
            (self.path / part).mkdir()
        (self.path / "config.resolved.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (self.path / "command.txt").write_text(subprocess.list2cmdline([sys.executable, *sys.argv]), encoding="utf-8")
        self.meta = {
            "run_id": self.id, "method": config["method"], "dataset": config["dataset"]["name"],
            "classifier": config["classifier"]["name"], "task": task, "profile": config["profile"],
            "seed": config["seed"], "config_sha256": json_hash(config), "status": "running",
            "started_at": now.isoformat(), "path": str(self.path), "python": sys.version,
            "executable": sys.executable, "platform": platform.platform(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "exploratory": config["profile"] == "smoke", "artifacts": {},
        }
        self.meta["packages"] = {name: importlib.metadata.version(name)
                                 for name in ("torch", "torchvision", "numpy", "Pillow", "PyYAML", "scipy", "blobfile", "torchsde", "timm", "ml-collections")}
        try:
            self.meta["git_commit"] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
            diff = subprocess.check_output(["git", "-C", str(ROOT), "diff", "HEAD"], stderr=subprocess.DEVNULL)
            (self.path / "source_diff.patch").write_bytes(diff)
        except (subprocess.SubprocessError, OSError):
            self.meta["git_commit"] = None
        source_files = {str(p.relative_to(ROOT)): file_hash(p) for folder in ("src", "scripts") for p in (ROOT / folder).rglob("*.py")}
        atomic_json(self.path / "source_manifest.json", source_files)
        self.meta["source_sha256"] = json_hash(source_files)
        for name in ("third_party/sources.json",):
            if (ROOT / name).is_file():
                atomic_json(self.path / "third_party_sources.json", json.loads((ROOT / name).read_text(encoding="utf-8")))
        self.save()

    def save(self):
        atomic_json(self.path / "metadata.json", self.meta)

    def record(self, name: str, value):
        self.meta["artifacts"][name] = value
        self.save()

    def log(self, **values):
        with (self.path / "logs/metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(values, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(values, ensure_ascii=False), flush=True)

    def checkpoint(self, name: str, payload: dict) -> Path:
        path = self.path / "checkpoints" / f"{name}.pt"
        temp = path.with_suffix(".tmp")
        # Commit the checkpoint bytes before making the new slot visible to a resumed run.
        with temp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        registry = resolve_path(self.config["paths"]["checkpoints"]) / "registry" / self.config["method"] / f"{self.id}__{name}.json"
        atomic_json(registry, {"path": str(path), "sha256": file_hash(path), "run_id": self.id, "method": self.config["method"], "format": payload.get("format"), "profile": self.config["profile"]})
        return path

    def __enter__(self):
        self._stream = (self.path / "logs/console.log").open("a", encoding="utf-8")
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(sys.stdout, self._stream), Tee(sys.stderr, self._stream)
        print(f"RUN_DIR={self.path}", flush=True)
        return self

    def __exit__(self, kind, error, trace):
        self.meta["status"] = "completed" if error is None else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        self.meta["finished_at"] = datetime.now(timezone.utc).isoformat()
        if error is not None:
            self.meta["error"] = str(error)
            traceback.print_exception(kind, error, trace)
        self.save()
        record = {k: self.meta.get(k) for k in ("run_id", "method", "dataset", "classifier", "task", "profile", "status", "path", "started_at", "finished_at")}
        atomic_json(self.output_root / "_index" / f"{self.id}.json", record)
        sys.stdout, sys.stderr = self._stdout, self._stderr
        self._stream.close()


def rebuild_indexes(output_root: Path) -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output_root / "_index").glob("*.json"))]
    if not rows:
        return
    for method in (None, *sorted({r["method"] for r in rows})):
        path = output_root / "index.csv" if method is None else output_root / method / "index.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([r for r in rows if method is None or r["method"] == method])
