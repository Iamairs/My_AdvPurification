"""Build the offline report directly from released tables. No dependencies or network access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pair_tables as pt

TAB = pt.DOC/"tables"
HERE = Path(__file__).resolve().parent
SPLITS = ("test", "detail", "single_test", "matched_single")
NAMES = {"res": "ResNet-18", "other": "旧 ResNet-18", "mob": "MobileNet-v1",
         "vit": "ViT-Tiny", "swin": "Swin-T", "vgg": "VGG-19"}
FAMILIES = {"prior": "原先验", "direct75": "直接配对", "bridge75": "普通桥", "roll75": "纠偏桥"}
METHODS = {"plain": "仅恢复", "fit": "特征匹配", "zero": "零容差", "q50": "中位数容差",
           "q90": "90% 容差", "fit15": "特征匹配 · 强", "zero_15": "零容差 · 强",
           "q50_15": "中位数容差 · 强", "q90_15": "90% 容差 · 强", "late": "后十步 90% 容差"}
METHODS.update({"input_"+key: "直接改输入 · "+METHODS[key] for key in ("fit", "zero", "q50", "q50_15")})
KEYS = ("model", "method", "route")
READING = ("hit", "original_hit", "damaged", "repaired", "strict", "lost", "gained")
QUALITY = (*pt.KEYS, "displacement", "five", "ext2_damaged", "ext2_strict")
REFERENCE = ("reference", "kept", "spoiled", "loss_vs_ref", "gain_over_ref", "agrees")


def model_name(tag):
    name, level = tag.removesuffix("_single").rsplit("_", 1)
    if tag == "prior_180_single":
        return "180 档 原方案"
    branch = "单路径" if tag.endswith("_single") else "双路径"
    return f"{level} 档 {FAMILIES[name]} · {branch}"


def numeric(row, fields):
    return {f: int(row[f]) if row[f].isdigit() else round(float(row[f]), 6) for f in fields}


def index(file, suffix=()):
    result = {}
    for row in pt.csv_rows(file):
        key = tuple(row[k] for k in (*KEYS, *suffix))
        if key in result or row["n"] != "2425":
            raise ValueError(f"{file} repeated row or changed test denominator")
        result[key] = row
    return result


def build(parts):
    data = {}
    registry = {}
    for part in parts:
        folder = TAB/part
        results = index(folder/"summary.csv")
        readings = index(folder/"readers.csv", ("reader",))
        refs = index(folder/"reference.csv")
        if len(results)*len(NAMES) != len(readings) or results.keys() != refs.keys():
            raise ValueError("Missing summary or reader record")
        for (tag, method, route), row in results.items():
            registry[tag] = model_name(tag)
            chips = data.setdefault(route, {})
            readers = {r: numeric(readings[tag, method, route, r], READING) for r in NAMES}
            quality = numeric(row, QUALITY)
            if method == "raw":
                raw = dict(q=quality, r=readers)
                if raw != chips.setdefault("raw", raw):
                    raise ValueError("The fixed input changed across conditions")
                continue
            if method not in METHODS:
                raise ValueError(f"Unmapped method {method}")
            entry = dict(q=quality, r=readers, ref=numeric(refs[tag, method, route], REFERENCE), part=part)
            dest = chips.setdefault(tag, {})
            if method in dest:
                raise ValueError("Repeated comparison")
            for r, stats in readers.items():
                if stats["hit"] != int(row[r]) or stats["strict"] > stats["repaired"] or stats["repaired"] > stats["damaged"]:
                    raise ValueError("Invalid hit or strict count")
            dest[method] = entry
    for route, chips in data.items():
        raw = chips["raw"]
        for tag, jobs in chips.items():
            if tag == "raw":
                continue
            for name, result in jobs.items():
                for r, v in result["r"].items():
                    if v["hit"] != raw["r"][r]["hit"]+v["gained"]-v["lost"]:
                        raise ValueError(f"{route}/{tag}/{name}/{r} inconsistent chip transitions")
    if len(data) != 11 or any("prior_180_single" not in v for v in data.values()):
        raise ValueError("Incomplete fixed inputs")
    return dict(n=2425, data=data, readers=NAMES, models=registry, methods=METHODS,
                choice=pt.read(pt.DOC/"test_plan.json")["chosen"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview", type=Path, help="Local smoke preview from completed main groups")
    preview = p.parse_args().preview
    results = build(("test",) if preview else SPLITS)
    if not preview and len(results["models"]) != 13:
        raise ValueError("Incomplete comparison matrix")
    raw = json.dumps(results, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    shell = (HERE/"explorer.html").read_text(encoding="utf-8")
    if shell.count("{{RESULTS}}") != 1:
        raise ValueError("Missing data block")
    dest = preview if preview else pt.DOC.parent/"交互对照.html"
    dest.write_text(shell.replace("{{RESULTS}}", raw), encoding="utf-8", newline="\n")
    print(dest, len(results["models"]), "models", len(results["data"]), "sources")
