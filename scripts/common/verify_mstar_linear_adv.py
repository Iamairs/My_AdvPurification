"""Verify the supplied linear MSTAR test package without running or regenerating attacks."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_linear_cache import LinearArchive, SUMS

CFG = "configs/experiments/shared/mstar_linear_cached.yaml"


def verify():
    cfg = load_config(CFG)
    data = make_dataset(cfg, "test", full=True)
    archive = LinearArchive(cfg["paths"]["mstar_linear_adv"], data)
    names = sorted({row["model"] for row in archive.groups.values()})
    hashes = {}
    for name in names:
        model = load_config(CFG, overlays=[f"configs/classifiers/mstar_linear_{name}.yaml"])["classifier"]
        hashes[name] = file_hash(resolve_path(model["checkpoint"]))
        if hashes[name] != model["sha256"]:
            raise ValueError(f"Unmatched classifier {name}")
    for i in range(len(data)):
        x, y, sid = data[i]
        j = archive.index[sid]
        if y != archive.labels[j] or not np.array_equal(archive.clean[j], x.numpy()):
            raise ValueError(f"Different clean image or label at {sid}")
    summary = {}
    for key, entry in archive.groups.items():
        group = archive.group(key, hashes[entry["model"]])
        z = group.scores
        correct = z["clean_predictions"] == z["labels"]
        success = correct & (z["adv_predictions"] != z["labels"])
        if (not np.array_equal(success, z["attack_success"]) or success.sum() != entry["successful_attacks"]
                or correct.sum() != entry["clean_correct"] or (z["linf"] == 0).sum() != entry["unchanged"]):
            raise ValueError(f"Archive prediction summary differs in {key}")
        ids = list(group.rows)
        for start in range(0, len(ids), 64):
            group.fetch(ids[start:start+64])
        summary[key] = dict(count=len(ids), clean_correct=int(correct.sum()), successful=int(success.sum()),
                            sample_ids_sha256=json_hash(z["sample_ids"].tolist()),
                            linf_max=float(z["linf"].max()), l2_max=float(z["l2"].max()),
                            adv_sha256=entry["adv_sha256"])
        print("verified", key, len(ids), flush=True)
    for filename in archive.hashes:
        archive.checked_file(filename)
    count = sum(r["count"] for r in summary.values())
    successful = sum(r["successful"] for r in summary.values())
    if (len(summary), count, successful) != (32, archive.manifest["attack_outputs"], archive.manifest["successful_attacks"]):
        raise ValueError("Wrong number of archived inputs")
    result = dict(dataset=data.dataset_version, manifest=data.manifest_sha256, clean_count=len(data),
                  evaluation_count=len(archive.evaluation), checksums_sha256=SUMS, files=len(archive.checked),
                  classifiers=hashes, outputs=count, successful_as_recorded=successful, groups=summary)
    print("verified", len(archive.checked), "files,", count, "outputs,", successful, "recorded successes")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="outputs/shared/mstar_soc_linear_v1/attack_archive.json")
    args = parser.parse_args()
    atomic_json(resolve_path(args.out), verify())
