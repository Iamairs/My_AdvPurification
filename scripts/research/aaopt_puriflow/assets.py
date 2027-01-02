"""Check/download SR weights and upstream parity archives; never replace an existing file."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT, resolve_path
from advpur.research.aaopt import pairs
from advpur.research.puriflow.super_resolution import settings


def check(path, digest, commit):
    if digest and file_hash(path) != digest:
        raise ValueError(f"Unexpected digest for {path.name}")
    if commit:
        with zipfile.ZipFile(path) as z:
            if z.comment.decode() != commit:
                raise ValueError(f"Unexpected upstream commit in {path.name}")


def ensure(path, url, fetch, *, digest=None, commit=None):
    if not url.startswith("https://") or not any(path.is_relative_to(ROOT / n) for n in ("tmp", "checkpoints")):
        raise ValueError("Unexpected artifact location")
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as place:
            tmp = Path(place) / "download"
            request = urllib.request.Request(url, headers={"User-Agent": "advpur-AAOpt-PuriFlow"})
            with urllib.request.urlopen(request, timeout=90) as response, tmp.open("wb") as target:
                while block := response.read(1024**2):
                    target.write(block)
            check(tmp, digest, commit)
            if path.exists():
                raise FileExistsError(path)
            tmp.rename(path)
    check(path, digest, commit)
    print(path.relative_to(ROOT), digest or commit)


def main(fetch, parity):
    cfg = settings()
    for key in ("mdsr", "real_x2"):
        info = cfg[key]
        ensure(resolve_path(info["checkpoint"]), info["url"], fetch, digest=info["sha256"])
    if parity:
        for name, repo, commit in (
            ("aacode", "rooshenasgroup/aaopt", pairs.plan()["upstream"]),
            ("edrepo", "sanghyun-son/EDSR-PyTorch", cfg["mdsr"]["commit"]),
            ("score", "zzzhangboya/ScoreOpt", cfg["iosd"]["commit"]),
        ):
            ensure(ROOT / "tmp/aaopt_puriflow" / (name+".zip"),
                   f"https://api.github.com/repos/{repo}/zipball/{commit}", fetch, commit=commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    main(args.fetch, args.parity)
