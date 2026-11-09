from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import uuid

from ..common.artifacts import atomic_json, json_hash
from ..common.config import resolve_path
from ..common.models.classifier import classifier_identity


def compare(config, run_paths):
    if not run_paths:
        run_paths = config.get("comparison", {}).get("runs", [])
    if not run_paths:
        raise ValueError("Provide explicit completed evaluation run directories")
    rows, source_records, signature = [], [], None
    base_classifier_hash = None
    for path in run_paths:
        path = resolve_path(path)
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed" or "summary" not in meta["artifacts"]:
            raise ValueError(f"Run is not a completed evaluation: {path}")
        if meta["profile"] == "smoke" and not config.get("comparison", {}).get("include_smoke", False):
            raise ValueError("Smoke results must be explicitly allowed and cannot be used for thesis claims")
        import yaml
        cfg = yaml.safe_load((path / "config.resolved.yaml").read_text(encoding="utf-8"))
        data = meta["artifacts"]["data"]
        summary = meta["artifacts"]["summary"]
        protocol = {"manifest_sha256": data["manifest_sha256"], "ids": data["sample_ids_sha256"], "content_sha256": data["content_sha256"], "classes": data["classes"],
                    "experiment_mode": cfg.get("experiment_mode", "full_system"),
                    "attacks": cfg.get("attacks", []), "batch_size": cfg.get("evaluation", {}).get("batch_size"),
                    "repeats": summary["prediction_repeats"], "profile": meta["profile"]}
        current = json_hash(protocol)
        if signature is not None and signature != current:
            raise ValueError("Cannot merge differing sample sets, class orders, attack protocols, batch sizes or profiles")
        signature = current
        classifier_hash = classifier_identity(meta["artifacts"]["models"]["classifier"])
        if meta["artifacts"]["models"].get("experts"):
            # Also repair comparisons of historical runs that recorded an unused
            # base classifier as classifier while actually predicting by experts.
            classifier_hash = json_hash({"experts": [classifier_identity(r) for r in meta["artifacts"]["models"]["experts"]], "rrpd": {k: cfg.get("rrpd", {}).get(k) for k in ("random_weights", "fusion", "scale", "per_sample_weights")}})
        if base_classifier_hash and classifier_hash != base_classifier_hash and not config.get("comparison", {}).get("allow_different_classifiers", False):
            raise ValueError("Classifiers differ; explicitly enable full-system comparison")
        base_classifier_hash = classifier_hash
        row = {"method": meta["method"], "run_id": meta["run_id"], "seed": meta["seed"], "profile": meta["profile"],
               "experiment_mode": cfg.get("experiment_mode", "full_system"),
               "dataset": cfg.get("dataset", {}).get("name"), "classifier": cfg.get("classifier", {}).get("name"),
               "variant": cfg.get("reproduction", {}).get("variant", meta["method"]),
               "count": summary["count"], "clean_accuracy": summary["clean_accuracy"],
               "empirical_union_accuracy": summary["empirical_union_accuracy"], "seconds_per_image": summary["clean_seconds_per_image"],
               "nfe_per_draw": summary["purification_nfe_per_draw"], "path": str(path)}
        row.update({name + "_accuracy": value["accuracy"] for name, value in summary["attacks"].items()})
        rows.append(row)
        source_records.append({"path": str(path), "run_id": meta["run_id"], "signature": current})
    comparison_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = resolve_path(config["paths"]["outputs"]) / "comparisons" / config.get("comparison", {}).get("suite", "baselines") / config["dataset"]["name"] / config["classifier"]["name"] / comparison_id
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "comparison.json", {"sources": source_records, "protocol_sha256": signature, "config": config})
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    columns = ["method", "variant", "dataset", "classifier", "seed", "profile", "count", "clean_accuracy", "empirical_union_accuracy", "seconds_per_image", "nfe_per_draw"]
    lines = ["# 基线比较", "", "> smoke 结果仅用于流程验证；有限攻击结果不构成认证保证。", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(f"{row[c]:.6f}" if isinstance(row[c], float) else str(row[c]) for c in columns) + " |")
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [r"\begin{tabular}{lrrr}", r"Method & Clean (\%) & Empirical union (\%) & Seconds/image \\", r"\hline"]
    for row in rows:
        method = row["method"].replace("_", r"\_")
        lines.append(f"{method} & {row['clean_accuracy']*100:.2f} & {row['empirical_union_accuracy']*100:.2f} & {row['seconds_per_image']:.4f} " + r"\\")
    lines.append(r"\end{tabular}")
    (output / "results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"COMPARISON_DIR={output}")
    return output
