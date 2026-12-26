"""Mechanical model selection on the registered two-source development cohort."""
import argparse
import hashlib
import json

import tables


def candidates(scores, raw):
    lookup = {(r["model"], r["method"], r["route"]): r for r in scores}
    if len(lookup) != len(scores):
        raise ValueError("Duplicate comparisons")
    rows = []
    for (model, name, rt), a in lookup.items():
        native = a["native"]
        if rt != "clean" or name not in (native, native+"_mild", native+"_medium"):
            continue
        b, c = [lookup[model, name, k] for k in ("pgd", "old")]
        if not all(int(r["n"]) == 413 for r in (a, b, c)):
            raise ValueError("Expected matched development panels")
        clean = int(a["correct"])
        eligible = clean >= 409
        better = all(float(q["rmse"]) < float(raw[route]["rmse"]) and
                     float(q["ssim"]) > float(raw[route]["ssim"]) for q, route in ((b, "pgd"), (c, "old")))
        rows.append(dict(model=model, method=name, clean=clean, clean_rmse=float(a["rmse"]),
                         current_correct=int(b["correct"]), previous_correct=int(c["correct"]),
                         current_five=int(b["fix_five"]), previous_five=int(c["fix_five"]),
                         worst_five=min(int(r["fix_five"]) for r in (b, c)),
                         total_five=sum(int(r["fix_five"]) for r in (b, c)),
                         worst_correct=min(int(r["correct"]) for r in (b, c)),
                         eligible=eligible, recognition_ok=eligible and better))
    if not rows:
        raise ValueError("Empty model grid")
    return rows


def ranking(row):
    return row["worst_five"], row["total_five"], row["worst_correct"], -row["clean_rmse"]


def select(rows):
    primary = max((r for r in rows if r["eligible"]), key=ranking)
    secondary = max((r for r in rows if r["recognition_ok"]),
                    key=lambda r: (r["worst_correct"], *ranking(r)))
    return dict(primary=primary, recognition=secondary)


def main(tag):
    root = tables.DOC/"fidelity_comparison"/tag
    file = root/"scores.csv"
    raw = {r["route"]: r for r in tables.read_rows(tables.DOC/"foundation/scores.csv") if r["method"] == "raw"}
    rows = candidates(tables.read_rows(file), raw)
    ranking_table = sorted(rows, key=ranking, reverse=True)
    result = select(rows)
    print(result)
    tables.write(root/"ranking.csv", ranking_table)
    record = dict(scores=hashlib.sha256(file.read_bytes()).hexdigest(),
                  selection=hashlib.sha256((tables.DOC.parent/"验证约定.md").read_bytes()).hexdigest(), **result)
    path = root/"selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8-sig")) != record:
        raise ValueError("Selection has changed")
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    main(p.parse_args().tag)
