"""Read the public CSV/JSON/HTML artifacts without loading PyTorch or the local experiment cache."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parents[4]/"docs/research/diffpure/first_step_readout"
DATA = HERE/"results"


def read(name):
    with (DATA/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, name):
    if not ok:
        raise ValueError(f"Unverified record: {name}")


def near(a, b, name):
    require(abs(float(a)-float(b)) < .00001, (name, a, b))


def groups(rows, keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def audit_table(prefix, labels):
    per = read(prefix+"items")
    table = groups(per, ("route", "method"))
    scores = groups(read(prefix+"by_seed"), ("route", "method"))
    single_name = "factor_scores" if prefix else "scores"
    averages = groups(read(single_name), ("route", "method"))
    require(table.keys() == scores.keys() == averages.keys(), prefix+"coverage")
    if prefix:
        routes = ("clean", "pgd")
        methods = json.loads((DATA/"factors.json").read_text(encoding="utf-8"))["transforms"]
    else:
        routes = ("clean", "pgd", "old")
        methods = ["raw", "gaussian_plus", "first_plus", "first_minus", "shift", "scale",
                   "linear_mean", "linear", "mlp_gaussian", "minus_gaussian", "pair_gaussian",
                   "mlp_raw", "minus_full", "pair_full"]
        controls = json.loads((DATA/"probes.json").read_text(encoding="utf-8"))["controls"]
        methods.extend("mlp_"+k for k in controls)
    require(set(scores) == {(rt, name) for rt in routes for name in methods}, prefix+"methods")
    for key, block in table.items():
        headers = [(r["sample"], r["label"]) for r in block]
        require(len(block) == 413 and len(set(headers)) == 413 and dict(headers) == labels, key)
        seeds = {row["seed"]: row for row in scores[key]}
        require(set(seeds) in ({"0"}, {"2501", "2502", "2503"}) and len(seeds) == len(scores[key]), key)
        chosen = seeds.get("2501", seeds.get("0"))
        hits = sum(r["label"] == r["prediction"] for r in block)
        require(0 <= hits <= 413 and hits == int(chosen["hits"]), key)
        require(all((float(r["margin"]) > 0) == (r["label"] == r["prediction"]) for r in block), key)
        near(mean(float(r["margin"]) for r in block), chosen["margin"], key)
        require(len(averages[key]) == 1, key)
        average = averages[key][0]
        near(100*mean(int(v["hits"]) for v in seeds.values())/413, average["pct"], key)
        if not prefix:
            near(sum(float(r["top1"]) for r in block), chosen["top1"], key)
            near(100*mean(float(v["top1"]) for v in seeds.values())/413, average["within_top1"], key)
    return per


def check_paired():
    for file in ("swap", "direction"):
        rows = read(file)
        require(len(rows) == (24 if file == "swap" else 16), file)
        for row in rows:
            hits = json.loads(row["hits"])
            require(len(hits) == 3 and all(0 <= n <= 413 for n in hits), row)
            near(mean(hits)*100/413, row["pct"], file)
    for block in groups(read("swap"), ("field", "base", "mode")).values():
        require(len(block) == 2, "crossover")
        if block[0]["mode"] != "natural":
            near(block[0]["rms"], block[1]["rms"], "equal norm")
    for row in read("history_paired"):
        require(int(row["n"]) == 2425, "test denominator")
        amount = int(row["rescued"])-int(row["lost"])
        require(int(row["hits"])-int(row["before"]) == amount, "paired counts")
        near(100*amount/2425, row["delta"], "paired difference")
    for row in read("fields"):
        members = [r for r in read("fields_items") if r["route"] == row["route"]]
        require(len(members) == 413 and sum(r["label"] == r[row["view"]] for r in members) == int(row["hits"]), row)


def check_visuals(items):
    html = (HERE/"交互实例.html").read_text(encoding="utf-8")
    experiment = json.loads(next(line[11:] for line in html.splitlines() if line.startswith("const data=")))
    look = {(Path(r["sample"]).stem, r["label"], r["method"]): r for r in items if r["route"] == "pgd"}
    require(len(look) == len(items)//3, "unique class / file identifiers")
    require(len(experiment["cards"]) == 3 and len(experiment["methods"]) == 10, "illustrations")
    for card in experiment["cards"]:
        for name, result in card["results"].items():
            record = look[card["name"], str(card["y"]), name]
            logits = result["logits"]
            require(int(record["prediction"]) == logits.index(max(logits)), card["name"])
            near(result["rank"], record["rank"], card["name"])
            near(result["margin"], record["margin"], card["name"])
            near(logits[card["y"]]-max(v for i, v in enumerate(logits) if i != card["y"]),
                 result["margin"], card["name"])
    for doc in HERE.glob("*.md"):
        for target in re.findall(r"\]\(([^)#]+)", doc.read_text(encoding="utf-8")):
            if "://" not in target:
                require((HERE/target).exists(), (doc.name, target))


def main():
    replay = read("replay")
    labels = {row["sample"]: row["label"] for row in replay}
    require(len(replay) == 1239 and len(labels) == 413 and all(r["archived"] == r["replay"] for r in replay),
            "replayed predictions")
    require(sum(len(read(file)) for file in ("training", "noise_train", "factor_training")) == 48, "fit count")
    items = audit_table("", labels)
    extra = audit_table("factor_", labels)
    check_paired()
    check_visuals(items)
    print("OK", len(replay), "replays,", len(items)+len(extra),
          "development outcomes, paired comparisons, 30 illustrated predictions and local links")


if __name__ == "__main__":
    main()
