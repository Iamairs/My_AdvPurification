"""Recount archived decisions with the standard library, without images, model weights or PyTorch."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT/"src/advpur/research/diffpure/mstar_linear/spatial"
DOC = ROOT/"docs/research/diffpure/mstar_linear/spatial"
RESULTS = DOC/"results"
READERS = ("resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16")


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(stem):
    with (RESULTS/(stem+".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def decisions(data, source, method, n):
    """Labels cycle 0..9 by design. The saved four-way image improvement bit is an input here."""
    reader = "resnet18" if source == "clean" else source
    clean, before = data["clean"]["input"][reader], data[source]["input"][reader]
    now = data[source][method]
    normal = data["clean"][method][reader]
    verify(n % 10 == 0 and n > 0, "Invalid sample size")
    for name in (*READERS, "strict", "improved"):
        alphabet = "01" if name in ("strict", "improved") else "0123456789"
        verify(len(now[name]) == n and set(now[name]) <= set(alphabet), "Wrong decision vector")
    counts = dict.fromkeys(("correct", "clean_lost", "eligible", "recovered", "all_correct",
                            "strict", "all_strict", "others_all", "improved", *READERS), 0)
    for i in range(n):
        truth = str(i % 10)
        correct = {k: now[k][i] == truth for k in READERS}
        eligible = clean[i] == truth and before[i] != truth
        recovered = eligible and correct[reader]
        improved = now["improved"][i] == "1"
        all_ok = all(correct.values())
        strict = recovered and improved
        verify(strict == (now["strict"][i] == "1"), f"{source}/{method}/{i}: strict flag disagrees")
        for k, v in dict(correct=correct[reader], eligible=eligible, recovered=recovered,
                         clean_lost=clean[i] == truth and normal[i] != truth,
                         all_correct=all_ok, strict=strict, all_strict=eligible and improved and all_ok,
                         others_all=all(correct[k] for k in READERS if k != reader), improved=improved,
                         **correct).items():
            counts[k] += int(v)
    return counts


def recount(stem, report):
    data = report["predictions"]
    table = rows(stem)
    expected = {(s, m) for s, methods in data.items() for m in methods}
    for r in table:
        s, m = r["source"], r["method"]
        expected.remove((s, m))
        for key, count in decisions(data, s, m, int(r["n"])).items():
            verify(int(r[key]) == count, f"{stem}/{s}/{m}/{key}: mismatch")
        if stem == "test" and m == "joint" and s != "clean":
            print(s, "correct", r["correct"], "recovered", r["recovered"], "/", r["eligible"],
                  "strict", r["strict"], "all readers", r["all_correct"])
    verify(not expected, "Missing archived rows")
    return len(table)


def run():
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*.json")}
    files = {}
    n = 0
    for name, meta in records.items():
        for k, value in meta.get("tables", {}).items():
            path = RESULTS/(k if k.endswith(".csv") else k+".csv")
            verify(files.setdefault(path, value) == value, f"Incompatible digests for {path.name}")
        if "intervals" in meta:
            files[RESULTS/(name.removesuffix("_audit")+"_intervals.csv")] = meta["intervals"]
        if "table" in meta:
            files[RESULTS/(name+".csv")] = meta["table"]
        if "predictions" in meta:
            n += recount(name, meta)
    verify(set(files) == set(RESULTS.glob("*.csv")), "A CSV is missing or not covered by a digest")
    for path, value in files.items():
        verify(digest(path) == value, f"{path.name}: changed CSV")
    figures = records["examples"]["figures"]
    for name, value in figures.items():
        verify(digest(DOC/"figures"/name) == value, f"{name}: changed figure")
    train = records["training"]
    models = {k: v["sha256"] for k, v in train["groups"].items()}
    verify(train["settings"]["identity"] == records["local"]["identity"], "Changed local calibration")
    for plan, size in (("dev", 100), ("dev_repeat", 100), ("test", 200)):
        item = records[plan]
        spec = item["protocol"]
        verify(spec["name"] == plan and spec["count"] == size and spec["training"] == train["table"]
               and spec["models"] == models and list(item["predictions"]) == spec["sources"]
               and all(list(v) == spec["methods"] for v in item["predictions"].values()), "Different experiment")
        verify(spec["script"] == digest(SRC/"evaluation.py") and item["summarizer"] == digest(SRC/"summary.py"),
               "Changed scoring code")
        verify(records["errors_"+plan]["parents"]["main"] == item["tables"], "Incompatible error tables")
    verify(records["examples"]["indices"] == records["bright"]["samples"], "Different example indices")
    verify(records["examples"]["baseline"] == records["bright"]["parent"] == records["test"]["tables"],
           "Different test cohort")
    print("Checked", n, "rows,", len(files), "CSV files and", len(figures), "figures")


if __name__ == "__main__":
    run()
