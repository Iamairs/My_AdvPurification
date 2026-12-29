"""Stage 0 of the shared first-estimate pilot. Requires one visible GPU and existing training pairs."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import first_geometry, inference, resources
from advpur.research.diffpure.mstar_linear.spatial import evidence as ev, gate, protocol as proto


def run(cfg, device, arithmetic):
    splits, identity = proto.development(cfg)
    model, _ = inference.load_trained("shared", device)
    pur = model.purifier
    coefficient = first_geometry.sigma(pur.process, 180)/(1-identity["training_gain"])
    print("calibrated 255s", coefficient*255, flush=True)
    rows, calibration, fits = gate.run(pur, splits, identity, device)
    spec = dict(scope="paired_spatial_development", identity=identity, arithmetic=arithmetic,
                code=proto.source_hashes(__file__, ev.__file__, gate.__file__, proto.__file__),
                scales=list(ev.SCALES), location_seed=ev.FIT_SEED, pixels_per_chip=ev.PIXELS,
                ridge=ev.PENALTY, coefficient=coefficient, passed=gate.passed(rows))
    path = proto.root(cfg)/"local.pt"
    digest = resources.save_tensor(path, dict(spec=spec, calibration=calibration, fits=fits))
    table = proto.RESULTS/"local.csv"
    proto.save_csv(table, rows)
    atomic_json(proto.RESULTS/"local.json", dict(**spec, model=digest, table=file_hash(table),
                variance=calibration["variance"].tolist(), peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
    for row in rows:
        print(row["route"], row["method"], round(row["rmse"], 5), round(row["edge_rmse"], 5),
              row["self_better_rmse"], row["self_better_edge_rmse"])
    print("passed", spec["passed"], "peak MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one physical GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
