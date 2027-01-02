"""Check registered external repositories and optional EDM weights. Never modify existing sources."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT, resolve_path
from advpur.research.mimicdiffusion import edm, resources as r, verify

SOURCES = dict(official="https://github.com/psky1111/MimicDiffusion.git", edm="https://github.com/NVlabs/edm.git")
EDM_URL = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl"


def checkout(key, download):
    cfg = r.plan()[key]
    folder = resolve_path(cfg["source"])
    if not folder.is_relative_to(ROOT / ("tmp" if key == "official" else "third_party")):
        raise ValueError("Source directory is not local to this project")
    sha = cfg["commit"]
    if download and not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as scratch:
            work = Path(scratch)/"checkout"
            subprocess.run(["git", "clone", "--no-checkout", SOURCES[key], str(work)], check=True)
            subprocess.run(["git", "-C", str(work), "checkout", "--detach", sha], check=True)
            if folder.exists():
                raise FileExistsError(folder)
            work.rename(folder)
    if not (folder/".git").exists():
        raise FileNotFoundError(f"Missing checkout for {key}. See --fetch.")
    rev = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
    if rev != sha or subprocess.check_output(["git", "-C", str(folder), "status", "--porcelain", "-uno"]):
        raise ValueError(f"Unexpected checkout at {folder}")
    print(key, sha)


def weights(download):
    spec = r.plan()["edm"]
    target = resolve_path(spec["checkpoint"])
    if not target.is_relative_to(ROOT / "checkpoints") or spec["sha256"] != edm.WEIGHT:
        raise ValueError("Unexpected weight configuration")
    if download and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            tmp = Path(scratch) / "edm.pkl"
            digest = hashlib.sha256()
            with urllib.request.urlopen(EDM_URL, timeout=60) as stream, tmp.open("xb") as out:
                while part := stream.read(1 << 20):
                    digest.update(part)
                    out.write(part)
            if digest.hexdigest() != edm.WEIGHT or tmp.stat().st_size != 223173327:
                raise ValueError("Downloaded checkpoint does not match the registered digest")
            if target.exists():
                raise FileExistsError(target)
            tmp.rename(target)
    if file_hash(target) != edm.WEIGHT:
        raise ValueError("Unexpected EDM weights")
    print(target.name, edm.WEIGHT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch missing public source checkouts and EDM weights")
    args = p.parse_args()
    for key in SOURCES:
        checkout(key, args.fetch)
    weights(args.fetch)
    verify.upstream()
    print("Public method, NCSN++ and external resources checked")
