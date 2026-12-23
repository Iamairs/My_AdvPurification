"""Audit stable-but-wrong predictions and the incremental value over routing."""
from collections import Counter
import csv

from experiment import DOC, source, write_rows
from summarize_adaptive import matched


def main():
    spec = source()
    controls = []
    failures = []
    with (DOC/"fixed_predictions.csv").open(encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    for route in ("clean","pgd","aa"):
        rows = [r for r in samples if r["route"] == route]
        if [r["sample"] for r in rows] != spec["ids"]["test"]:
            raise ValueError("ID mismatch")
        for r in rows:
            if spec["classifier"]["classes"][int(r["label"])] != r["sample"].split("/")[1]:
                raise ValueError("Class mismatch")
            r["switch"] = r["bank"] if float(r["bound"]) > 0 else r["ddim"]
            if float(r["bound"])<=0 and (float(r["gated_edit"])!=0 or r["gated"]!=r["ddim"]):
                raise ValueError("Inactive gates must be identity")
            if float(r["bound"])>0 and r["label"]!=r["bank"]:
                failures.append({k:r[k] for k in ("sample","route","label","bound","bank","ddim","gated")})
        for method, ref in (("template","bank"),("template","template_fc"),
                            ("switch","ddim"),("gated","switch"),("gated","bank")):
            hit = [r[method]==r["label"] for r in rows]
            base = [r[ref]==r["label"] for r in rows]
            controls.append(dict(route=route,method=method,ref=ref,correct=sum(hit),base=sum(base),
                                 different=sum(r[method]!=r[ref] for r in rows),**matched(hit,base)))
        print(route,Counter(r["bank"] for r in rows if r["label"]!=r["bank"]))
    write_rows(DOC/"routing.csv",controls)
    if failures:
        write_rows(DOC/"stable_errors.csv",failures)


if __name__=="__main__":
    main()
