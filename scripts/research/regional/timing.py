"""Synchronized observation-to-logits cost on the same resident MSTAR validation data."""

import statistics
import subprocess
import time

import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from learned_select import setup as learned_setup
from spatial_fit import load_evidence
from study import record
from train import config
from vp_compare import selected
from vp_grid import setup as vp_setup
from vp_select import resources

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.nine_bundle import load_nine
from advpur.research.regional.vp_policy import SpatialVP


def systems(cfg, clf):
    r = cfg["timing"]
    kind = r["family"]
    if kind == "nine":
        _, root = learned_setup(cfg)
        path = root / "nine_inference"
        info = read(root / "nine_replay.json")
        if info["manifest"] != file_hash(path / "regional.json"):
            raise ValueError("Export changed")
        for name in r["methods"][kind]:
            if "learned/" + name not in info["checks"]:
                raise ValueError("Untested inference variant")
            pur = load_nine(path, path="learned", method=name, device="cuda", bf16=True)
            yield name, pur, 9, info["manifest"]
    elif kind in ("short", "unit"):
        from adaptive_screen import get_prior

        _, root = vp_setup(cfg)
        lock = selected(cfg, kind)
        prior = get_prior(cfg, lock["model"])
        tex, digest = resources(cfg)
        val = root / kind / "validation"
        if (
            read(val / "replay.json")["protocol_sha256"]
            != file_hash(val / "protocol.json")
            or read(val / "protocol.json")["texture"] != digest
            or read(val / "protocol.json")["lock"] != lock
        ):
            raise ValueError("Different VP implementation")
        for name in r["methods"][kind]:
            ev = load_evidence(cfg)[0] if name in ("zone", "guard", "joint") else None
            pur = SpatialVP(
                prior, tex, lock, name, classifier=clf, evidence=ev, bf16=True
            ).eval()
            yield name, pur, lock["calls"], file_hash(val / "protocol.json")
    else:
        raise ValueError("Unsupported family")


def compute_processes():
    return (
        subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s = cfg["timing"]
    family = s["family"]
    path = resolve_path(s["output"]) / family
    path.mkdir(exist_ok=True, parents=True)
    clf, views, _, ids, meta = inputs(cfg, "validation")
    inputs_gpu = views["pgd10"][: max(s["batches"])].cuda()
    torch.cuda.synchronize()
    args = {
        "timing": s,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "classifier": meta["classifier"],
        "ids": list(ids[: len(inputs_gpu)]),
        "scope": "empirical single GPU latency including sampling noise, final classification and synchronization",
        "processes_before": len(compute_processes()),
        "precision": "BF16 U-Net, FP32 state and classifier",
        "sources": {},
    }
    stats = []
    samples = []
    for name, pur, nfe, origin in systems(cfg, clf):
        args["sources"][name] = origin
        for batch in s["batches"]:
            x = inputs_gpu[:batch]
            torch.cuda.manual_seed(s["seed"])
            times = []
            for i in range(s["warmups"] + s["repeats"]):
                torch.cuda.synchronize()
                if i == s["warmups"]:
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                logits = clf(pur(x))
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite timing output")
                if i >= s["warmups"]:
                    times.append(elapsed)
                    samples.append([name, batch, i - s["warmups"], elapsed])
            median = statistics.median(times)
            lower, _, upper = statistics.quantiles(times, n=4, method="inclusive")
            stats.append(
                [
                    name,
                    batch,
                    nfe,
                    median,
                    lower,
                    upper,
                    median / batch,
                    1000 * batch / median,
                ]
            )
            print(
                f"{name} n={batch} {median:.3f} ms, {median / batch:.3f} ms/image",
                flush=True,
            )
    args["processes_after"] = len(compute_processes())
    record(path / "protocol.json", args)
    pd.DataFrame(
        stats,
        columns=[
            "method",
            "batch",
            "nfe",
            "median_ms",
            "q25_ms",
            "q75_ms",
            "per_image_ms",
            "images_per_second",
        ],
    ).to_csv(path / "summary.csv", index=False)
    pd.DataFrame(samples, columns=["method", "batch", "repeat", "milliseconds"]).to_csv(
        path / "samples.csv", index=False
    )
    files = [path / name for name in ["protocol.json", "summary.csv", "samples.csv"]]
    (path / "SHA256SUMS").write_text(
        "".join(f"{file_hash(f)}  {f.name}\n" for f in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
