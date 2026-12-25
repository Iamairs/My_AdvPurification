"""Recount archived decisions without importing PyTorch, downloading weights or using a GPU."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

BASE = Path(__file__).resolve().parents[4]/"docs/research/diffpure/reference_mechanism"
TABLE = BASE/"results"
SIZES = dict(train=2334, test=2425, val=413, transfer=200, BMP2=857, T72=2712, outside=2025)
SEEDS = (42025, 42026, 42027)


def check(test, context):
    if not test:
        raise ValueError(f"Inconsistent archive: {context}")


def rows(name):
    with (TABLE/(name+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row, fields):
    return tuple(row[k] for k in fields)


def domain(row):
    d = row.get("domain")
    if d in ("new", "origin", "seen"):
        return "transfer"
    return row.get("split", "test") if d in (None, "soc") else d


def score(block, col, summary, count="correct", pct="pct"):
    hits = sum(r[col] == r["label"] for r in block)
    check(int(summary["n"]) == len(block) and (count is None or hits == int(summary[count])), (col, summary))
    if pct is not None:
        check(abs(100*hits/len(block)-float(summary[pct])) < .0001, (col, hits, summary))


class Audit:
    def __init__(self):
        self.labels = {}
        self.cohorts = {}
        self.rows = 0
        self.scores = 0

    def identities(self, block, group):
        labels = {r["sample"]: r["label"] for r in block}
        check(len(block) == len(labels) == SIZES[group], (group, "sample count", len(block), len(labels)))
        check(set(labels.values()) <= set(map(str, range(10))), "class index")
        check(labels == self.cohorts.setdefault(group, labels), (group, "id/label alignment"))
        for sid, value in labels.items():
            check(value == self.labels.setdefault(sid, value), (sid, value))

    def verify(self, summary, items, match, columns, expected, group=None):
        matching = match.split()
        batches = defaultdict(list)
        for r in rows(items):
            batches[key(r, matching)].append(r)
        for block in batches.values():
            self.identities(block, group or domain(block[0]))
            self.rows += len(block)
        records, used = rows(summary), set()
        check(len(records) == expected, (summary, len(records), expected))
        for r in records:
            name = key(r, matching)
            check(name in batches, (summary, name))
            for col in columns:
                field = col.format(**r)
                identity = name, field
                check(identity not in used, (summary, "duplicate", identity))
                used.add(identity)
                if summary == "local_images":
                    score(batches[name], field, r, None, field)
                elif summary == "support_refit":
                    score(batches[name], field, r, field.split("_")[-1], None)
                elif summary.startswith("capacity_history/"):
                    # Individual snapshots report integer counts. Only the two-seed summary has pct.
                    score(batches[name], field, r, pct=None)
                else:
                    score(batches[name], field, r)
                self.scores += 1
        check(set(batches) == {k for k, _ in used}, (summary, "orphan samples"))

    def common(self):
        self.verify("endpoints", "endpoints_items", "route", ["{method}"], 15)
        self.verify("factor", "factor_items", "split route variant", ["prediction"], 30)
        self.verify("residual_controls", "residual_controls_items", "route", ["{method}"], 45)
        self.verify("condition_readout", "condition_items", "actual condition route", ["{method}"], 120)
        self.verify("condition_pairs", "condition_pairs_items", "reader route", ["{method}"], 30)
        self.verify("condition_swap", "condition_swap_items", "route", ["{model}"], 98)
        self.verify("noise_matrix_test", "noise_matrix_test_items", "actual condition route", ["joint"], 18)
        self.verify("embedding_scores", "embedding_items", "split route", ["{mode}_{seed}"], 75)
        self.verify("decision_scores", "decision_items", "level route", ["{method}"], 54)
        self.verify("support_refit", "support_refit_items", "route",
                    ["{model}_complete", "{model}_block", "{model}_random"], 12)
        self.verify("ordinary_condition_scores", "ordinary_condition_items", "mode seed route layers",
                    ["predicted"], 63)
        self.verify("noise_training_scores", "noise_training_items", "split mode seed route", ["joint"], 30)
        self.verify("shift_scores", "shift_items", "domain route dy dx", ["{mode}_{layers}_{seed}"], 1944)
        self.verify("local_images", "local_images_items", "route method",
                    ["resnet", "mobile", "reference"], 35, "transfer")
        check(not self.cohorts["val"].keys() & self.cohorts["test"].keys(), "validation and test overlap")
        check(self.cohorts["transfer"].items() <= self.cohorts["test"].items(), "transfer subset")
        self.timing()

    @staticmethod
    def timing(prefix=""):
        meta = json.loads((TABLE/(prefix+"timing.json")).read_bytes())
        expected = {(str(b), m) for b in meta["batch_sizes"] for m in meta["nfe"]}
        runs = rows(prefix+"timing_runs")
        n = meta["repeats"]
        check(len(runs) == n*len(expected), "timing repetitions")
        for r in rows(prefix+"timing"):
            expected.remove((r["batch"], r["method"]))
            batch = [s for s in runs if key(s, ("batch", "method")) == key(r, ("batch", "method"))]
            check(len(batch) == n and {int(s["repeat"]) for s in batch} == set(range(n)), ("timing", r))
            ms = statistics.median(float(s["batch_ms"]) for s in batch)
            check(int(r["nfe"]) == meta["nfe"][r["method"]] and all(s["nfe"] == r["nfe"] for s in batch), r)
            check(abs(ms-float(r["median_ms"])) < 1e-6 and
                  abs(ms/int(r["batch"])-float(r["median_per_image_ms"])) < 1e-6, r)
        check(not expected, "missing benchmark methods")

    def images(self, directory):
        names = ("ddim", "late", "ramp", "mlp") if directory == "full" else (
            "raw", "ddim", "generated", "raw_15", "end_06")
        archive = defaultdict(list)
        for suffix in names if directory == "full" else ("items",):
            for r in rows(directory+"/"+suffix):
                check(r["method"] in names and suffix in (r["method"], "items"), (directory, suffix))
                archive[r["route"], r["method"], "full"].append(r)
                self.rows += 1
                if r["outside"] == "1":
                    archive[r["route"], r["method"], "outside"].append(r)
        check(len(archive) == (24 if directory == "full" else 50), directory)
        for (_, _, split), block in archive.items():
            self.identities(block, "test" if split == "full" else split)
        check(not self.cohorts["transfer"].keys() & self.cohorts["outside"].keys(), "outside mask")
        items = rows(directory+"/scores")
        check(len(items) == (114 if directory == "full" else 210), ("images", directory, len(items)))
        seen = set()
        for r in items:
            identity = key(r, ("split", "route", "reader", "method"))
            check(identity not in seen, (directory, identity))
            seen.add(identity)
            split, route, col, method = identity
            if method == "endpoint":
                # This historical method is under trajectory_reference rather than this archive.
                prior = BASE.parent/"trajectory_reference/results/fixed/test_images.csv"
                with prior.open(encoding="utf-8-sig", newline="") as stream:
                    ids = {x["sample"] for x in archive[route, "ddim", split]}
                    source = [v for v in csv.DictReader(stream) if v["route"] == route and v["sample"] in ids]
                score(source, "pred_edited", r)
            else:
                if method.startswith("png_"):
                    method, col = method[4:], "png_"+col
                elif method in ("reference", "mlp_reference"):
                    method, col = ("mlp" if method == "mlp_reference" else "ddim"), "reference"
                score(archive[route, method, split], col, r)
            self.scores += 1

    def matched_images(self):
        batches = defaultdict(list)
        for r in rows("local_full/matched_items"):
            batches[r["route"]].append(r)
            distance = min(float(r[m+"_size"]) for m in ("generated", "end_06"))
            check(abs(distance-float(r["matched"])) < 2e-5, ("distance", r["sample"]))
            check(-1.00001 <= float(r["cosine"]) <= 1.00001, ("cosine", r["sample"]))
            self.rows += 1
        check(len(batches) == 5, "missing matched routes")
        for block in batches.values():
            self.identities(block, "test")
        expected = {(route, reader) for route in batches for reader in ("resnet", "mobile")}
        for r in rows("local_full/matched"):
            route, reader = r["route"], r["reader"]
            expected.remove((route, reader))
            block = batches[route]
            for name in ("generated", "end_06"):
                score(block, name+"_"+reader, r, name, None)
                self.scores += 1
            for name in ("generated_size", "end_06_size", "matched", "cosine"):
                check(abs(statistics.mean(float(s[name]) for s in block)-float(r[name])) < 1e-6,
                      ("matched", route, name))
            before = [s["generated_"+reader] == s["label"] for s in block]
            after = [s["end_06_"+reader] == s["label"] for s in block]
            check(int(r["rescue"]) == sum(b and not a for a, b in zip(before, after)) and
                  int(r["spoiled"]) == sum(a and not b for a, b in zip(before, after)) and
                  abs(100*(sum(after)-sum(before))/len(block)-float(r["net_pp"])) < .0001, r)
        check(not expected, "missing matched comparison")

    def pair_endpoints(self):
        batches, indexed = defaultdict(list), {}
        cols = ("reference", "resnet", "mobile", "png_resnet", "png_mobile")
        for r in rows("pair_endpoints/items"):
            batches["full", r["route"], r["method"]].append(r)
            if r["outside"] == "1":
                batches["outside", r["route"], r["method"]].append(r)
            if r["method"] == "single":
                indexed[r["route"], r["sample"]] = key(r, cols)
            self.rows += 1
        check(len(batches) == 30, "missing pair_endpoints groups")
        for (split, _, _), block in batches.items():
            self.identities(block, "test" if split == "full" else split)
        for r in rows("local_full/items"):
            if r["method"] == "end_06":
                check(indexed.pop((r["route"], r["sample"])) == key(r, cols), ("baseline", r["sample"]))
        check(not indexed, "single baseline missing")
        missing = {(k, c) for k in batches for c in cols}
        for r in rows("pair_endpoints/scores"):
            k, col = key(r, ("split", "route", "method")), r["reader"]
            missing.remove((k, col))
            score(batches[k], col, r)
            self.scores += 1
        check(not missing, "missing pair_endpoints scores")
        for r in rows("pair_endpoints/paired"):
            split, route, method, col, base = key(r, ("split", "route", "method", "reader", "baseline"))
            if base not in ("single", "mean2", "reference"):
                continue
            data = batches[split, route, method]
            alt = data if base == "reference" else batches[split, route, base]
            other = "reference" if base == "reference" else col
            check([a["sample"] for a in data] == [b["sample"] for b in alt], ("order", r))
            delta = [(a[col] == a["label"])-(b[other] == b["label"]) for a, b in zip(data, alt)]
            check(len(delta) == int(r["n"]) and delta.count(1) == int(r["rescue"])
                  and delta.count(-1) == int(r["spoiled"])
                  and abs(100*sum(delta)/len(delta)-float(r["net_pp"])) < .0001, r)

    def capacity_endpoint(self):
        baseline = {}
        cols = ("reference", "resnet", "mobile", "png_resnet", "png_mobile")
        for r in rows("pair_endpoints/items"):
            if r["method"] in ("single", "pair2"):
                baseline[r["route"], r["sample"], "native_"+r["method"]] = r
        for r in rows("local_full/items"):
            if r["method"] in ("raw", "ddim"):
                baseline[r["route"], r["sample"], r["method"]] = r
        direct = {(r["sample"], r["route"]): r["mlp_2501"] for r in rows("matched_readers_capacity_items")
                  if r["method"] == "large_varied_100_180" and r["model"] == "42026"}
        routes = dict(clean="clean", res8_pgd="pgd", res8_autoattack="aa")
        groups = defaultdict(list)
        changes = 0
        for r in rows("capacity_endpoint/items"):
            route, sample, method = key(r, ("route", "sample", "method"))
            base = baseline[route, sample, "native_"+method]
            check(base["outside"] == r["outside"] and base["label"] == r["label"], (route, sample))
            if method == "single" and route in routes:
                diff = direct.pop((sample, routes[route])) != r["reference"]
                check(int(diff) == int(r["prior_disagreement"]), sample)
                changes += diff
            groups["full", route, method].append(r)
            if r["outside"] == "1":
                groups["outside", route, method].append(r)
            baseline[route, sample, method] = r
            self.rows += 1
        check(not direct and changes <= 3 and len(groups) == 20, "bad separate observer replay")
        missing = {(k, c) for k in groups for c in cols}
        for (split, _, _), v in groups.items():
            self.identities(v, "test" if split == "full" else "outside")
        for r in rows("capacity_endpoint/scores"):
            k, col = key(r, ("split", "route", "method")), r["reader"]
            missing.remove((k, col))
            score(groups[k], col, r)
            self.scores += 1
        check(not missing, "missing separate observer results")
        paired = rows("capacity_endpoint/paired")
        check(len(paired) == 270, "missing paired results")
        for r in paired:
            k = key(r, ("split", "route", "method"))
            col, ref = r["reader"], r["baseline"]
            delta = []
            for item in groups[k]:
                other = item["reference"] if ref == "reference" else baseline[k[1], item["sample"], ref][col]
                delta.append((item[col] == item["label"])-(other == item["label"]))
            check(int(r["n"]) == len(delta) and delta.count(1) == int(r["rescue"])
                  and delta.count(-1) == int(r["spoiled"])
                  and abs(100*sum(delta)/len(delta)-float(r["net_pp"])) < .0001, r)
        # Check both readers against the same source image, before and after rounding.
        joint = rows("capacity_endpoint/joint")
        rounding = rows("capacity_endpoint/quantization")
        conditional = rows("capacity_endpoint/reference")
        check((len(joint), len(rounding), len(conditional)) == (20, 40, 80), "endpoint group counts")
        for r in joint:
            block = groups[key(r, ("split", "route", "method"))]
            tests = [("both", True, True), ("only_resnet", True, False),
                     ("only_mobile", False, True), ("neither", False, False)]
            for name, a, b in tests:
                n = sum((t["resnet"] == t["label"]) == a and (t["mobile"] == t["label"]) == b for t in block)
                check(n == int(r[name]) and len(block) == int(r["n"]), r)
        for r in rounding:
            block = groups[key(r, ("split", "route", "method"))]
            col = r["reader"]
            output = "png_"+col
            effect = [(t[output] == t["label"])-(t[col] == t["label"]) for t in block]
            check(int(r["n"]) == len(block) and int(r["switches"]) == sum(t[col] != t[output] for t in block)
                  and int(r["rescue"]) == effect.count(1) and int(r["spoiled"]) == effect.count(-1)
                  and abs(100*sum(effect)/len(block)-float(r["net_pp"])) < .0001, r)
        for r in conditional:
            block = groups[key(r, ("split", "route", "method"))]
            subset = [t for t in block if (t["reference"] == t["label"]) == (r["reference"] == "hit")]
            col = r["reader"]
            effect = [(t[col] == t["label"])-(baseline[t["route"], t["sample"], "raw"][col] == t["label"])
                      for t in subset]
            check(len(subset) == int(r["n"]) and sum(t[col] == t["label"] for t in subset) == int(r["correct"])
                  and sum(t[col] == t["reference"] for t in subset) == int(r["follows"])
                  and int(r["rescued"]) == effect.count(1) and int(r["lost"]) == effect.count(-1), r)

    def capacity(self):
        pooled = defaultdict(list)
        for seed in SEEDS:
            stem = f"capacity_{seed}_"
            self.verify(stem+"scores", stem+"items", "mode seed actual split route", ["layer_{layers}"], 40)
            manifest = rows(stem+"models")
            check({m["mode"] for m in manifest} == {"fixed", "varied"} and len(manifest) == 2, stem)
            for k in ("initial", "order", "first_noise", "final_noise_state"):
                check(manifest[0][k] == manifest[1][k], (stem, k))
            check(all(int(m["step"]) == 25000 and int(m["seed"]) == seed for m in manifest), stem)
            for r in rows(stem+"scores"):
                pooled[key(r, ("split", "route", "layers", "mode", "actual"))].append(
                    100*int(r["correct"])/int(r["n"]))
        for r in rows("capacity_summary"):
            obs = pooled.pop(key(r, ("split", "route", "layers", "mode", "actual")))
            check(len(obs) == 3 and abs(statistics.mean(obs)-float(r["pct"])) < 1e-6 and
                  abs(statistics.stdev(obs)-float(r["pct_sd"])) < 1e-6, r)
        check(not pooled, "missing capacity summary")

    def ordinary(self, stage, total):
        prefix = f"matched_readers_{stage}_"
        self.verify(prefix+"scores", prefix+"items", "method model route", ["mlp_{seed}"], total*3*3)
        pooled = defaultdict(list)
        for r in rows(prefix+"scores"):
            pooled[r["method"], r["route"]].append(100*int(r["correct"])/int(r["n"]))
        for r in rows(prefix+"summary"):
            mean = pooled.pop((r["method"], r["route"]))
            check(len(mean) == int(r["models"])*int(r["readers"]) and
                  abs(statistics.mean(mean)-float(r["mean"])) < 1e-5, r)
        check(not pooled, prefix+"missing summary")

    def history(self, partial):
        pooled = defaultdict(list)
        finished = []
        fields = ("mode", "step", "actual", "layers", "split", "route")
        for seed in SEEDS[1:]:
            stem = f"capacity_history/{seed}_"
            if partial and not (TABLE/(stem+"scores.csv")).exists():
                print("pending development history", seed)
                continue
            self.verify(stem+"scores", stem+"items", "seed mode step actual split route", ["layer_{layers}"], 120)
            check(not self.cohorts["train"].keys() & (self.cohorts["val"].keys() | self.cohorts["test"].keys()),
                  "training and held-out overlap")
            finished.append(seed)
            models = {r["mode"]: r for r in rows(f"capacity_{seed}_models")}
            snapshots = {(r["mode"], int(r["step"])): r for r in rows(stem+"checkpoints")}
            check(len(snapshots) == 10, ("checkpoints", seed))
            for step in (5000, 10000, 15000, 20000, 25000):
                group = [snapshots[mode, step] for mode in ("fixed", "varied")]
                check(group[0]["noise_state"] == group[1]["noise_state"], ("unpaired noise", step))
            for mode, r in models.items():
                saved = snapshots[mode, 25000]
                check(saved["ema"] == r["ema"] and saved["checkpoint"] == r["sha256"], ("EMA", mode, seed))
            final = {key(r, ("mode", "actual", "layers", "route")): r
                     for r in rows(f"capacity_{seed}_scores") if r["split"] == "val"}
            for r in rows(stem+"scores"):
                check(r["split"] in ("train", "val") and int(r["seed"]) == seed, (stem, "cohort"))
                if r["split"] == "val" and r["step"] == "25000":
                    ref = final.pop(key(r, ("mode", "actual", "layers", "route")))
                    check(all(r[k] == ref[k] for k in ("correct", "direct", "n")), ("final scores", r))
                pooled[key(r, fields)].append(r)
            check(not final, "Missing final development result")
        if partial and (len(finished) != 2 or not (TABLE/"capacity_history/summary.csv").exists()):
            print("pending history summary")
            return
        for r in rows("capacity_history/summary"):
            group = pooled.pop(key(r, fields))
            check(len(group) == 2, r)
            for k in ("rmse", "concentration", "variance", "correct", "direct"):
                check(abs(statistics.mean(float(t[k]) for t in group)-float(r[k])) < 1e-6, r)
            check(abs(100*float(r["correct"])/int(r["n"])-float(r["pct"])) < 1e-6, r)
        check(not pooled, "missing history summary")

    def alignment(self, partial):
        pooled = defaultdict(list)
        finished = []
        for seed in SEEDS:
            stem = f"capacity_alignment/{seed}_"
            if partial and not (TABLE/(stem+"scores.csv")).exists():
                print("pending readout calibration", seed)
                continue
            self.verify(stem+"scores", stem+"items", "seed mode actual layers route", ["{method}"], 168)
            finished.append(seed)
            original = {key(r, ("mode", "actual", "route", "sample")): r
                        for r in rows(f"capacity_{seed}_items") if r["split"] == "test"}
            for r in rows(stem+"items"):
                base = original[key(r, ("mode", "actual", "route", "sample"))]
                check(r["train_full"] == base["layer_"+r["layers"]] and r["label"] == base["label"],
                      (stem, "mismatched baseline", r["sample"]))
            for r in rows(stem+"scores"):
                method = "subset_mean" if r["method"].startswith("subset_") else r["method"]
                name = key(r, ("mode", "actual", "layers", "route"))+(method,)
                pooled[name, seed].append(100*int(r["correct"])/int(r["n"]))
        if partial and (len(finished) != len(SEEDS) or not (TABLE/"capacity_alignment/summary.csv").exists()):
            print("pending readout calibration summary")
            return
        averaged = {}
        for r in rows("capacity_alignment/summary"):
            group = key(r, ("mode", "actual", "layers", "route", "method"))
            obs = []
            for seed in SEEDS:
                v = pooled.pop((group, seed))
                check(len(v) == (3 if r["method"] == "subset_mean" else 1), r)
                obs.append(statistics.mean(v))
            check(abs(statistics.mean(obs)-float(r["pct"])) < 1e-6 and
                  abs(statistics.stdev(obs)-float(r["sd"])) < 1e-6 and int(r["n"]) == 2425, r)
            averaged[group] = obs
        check(not pooled and len(averaged) == 120, "missing calibration statistic")
        paired = rows("capacity_alignment/paired")
        check(len(paired) == 96, "calibration paired effects")
        for r in paired:
            name = key(r, ("mode", "actual", "layers", "route"))
            diff = [a-b for a, b in zip(averaged[name+(r["method"],)], averaged[name+(r["baseline"],)])]
            check(abs(statistics.mean(diff)-float(r["net_pp"])) < 1e-6 and
                  abs(statistics.stdev(diff)-float(r["sd"])) < 1e-6, r)
        if partial and not (TABLE/"capacity_alignment/effects.csv").exists():
            print("pending clean-fit contrasts")
            return
        matched = rows("capacity_alignment/effects")
        check(len(matched) == 120, "unexpected clean-fit contrasts")
        for fit in ("centered", "affine", "subset_mean", "dev_fit"):
            data = {("krr_"+layers, route, seed, mode, q): [v]
                    for (mode, q, layers, route, method), values in averaged.items() if method == fit
                    for seed, v in zip(SEEDS, values)}
            contrasts = [r for r in matched if r["fit"] == fit]
            self.check_contrasts(data, ("krr_123", "krr_4"), contrasts)

    def capacity_effects(self):
        pooled = defaultdict(list)
        for seed in SEEDS:
            for r in rows(f"capacity_{seed}_scores"):
                if r["split"] == "test":
                    pooled["krr_"+r["layers"], r["route"], seed, r["mode"], r["actual"]].append(
                        100*int(r["correct"])/int(r["n"]))
        for r in rows("matched_readers_capacity_scores"):
            _, mode, q, e = r["method"].split("_")
            check(e == "180", r)
            pooled["mlp_4", r["route"], int(r["model"]), mode, q].append(
                100*int(r["correct"])/int(r["n"]))
        self.check_contrasts(pooled, ("krr_123", "krr_4", "mlp_4"), rows("capacity_effects"))

    @staticmethod
    def check_contrasts(pooled, readers, contrasts):
        missing = {(reader, route, name) for reader in readers
                   for route in ("clean", "pgd", "aa") for name in (
                       "varied_minus_fixed_at_180", "varied_minus_fixed_at_100",
                       "100_minus_180_in_fixed", "100_minus_180_in_varied", "interaction")}
        for r in contrasts:
            reader, route, name = key(r, ("reader", "route", "effect"))
            missing.remove((reader, route, name))
            effects = []
            for seed in SEEDS:
                def value(mode, q):
                    values = pooled[reader, route, seed, mode, str(q)]
                    check(len(values) == (3 if reader == "mlp_4" else 1), r)
                    return statistics.mean(values)
                a = value("fixed", 100)-value("fixed", 180)
                b = value("varied", 100)-value("varied", 180)
                if name.startswith("varied_minus_fixed_at_"):
                    level = name.split("_")[-1]
                    delta = value("varied", level)-value("fixed", level)
                else:
                    delta = {"100_minus_180_in_fixed": a, "100_minus_180_in_varied": b,
                             "interaction": b-a}[name]
                check(abs(delta-float(r[f"diff_{seed}"])) < 1e-6, r)
                effects.append(delta)
            check(float(r["lo"]) <= float(r["hi"]) and int(r["n"]) == SIZES["test"]
                  and abs(statistics.mean(effects)-float(r["net_pp"])) < 1e-6
                  and abs(statistics.stdev(effects)-float(r["sd"])) < 1e-6, r)
        check(not missing, "missing capacity contrasts")


def links():
    for path in BASE.glob("*.md"):
        for target in re.findall(r"\]\(([^ )]+)\)", path.read_text(encoding="utf-8-sig")):
            if "://" not in target:
                check((path.parent/target.split("#")[0]).exists(), (path, target))
    for path in TABLE.rglob("*.json"):
        json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="List and skip pending experiments")
    args = parser.parse_args()
    audit = Audit()
    audit.common()
    for folder in ("full", "local_full"):
        if args.partial and not (TABLE/folder/"scores.csv").exists():
            print("pending", folder)
        else:
            audit.images(folder)
    if args.partial and not (TABLE/"local_full/matched.csv").exists():
        print("pending distance matching")
    else:
        audit.matched_images()
    if args.partial and not (TABLE/"pair_endpoints/scores.csv").exists():
        print("pending paired endpoints")
    else:
        audit.pair_endpoints()
    if args.partial and not (TABLE/"pair_endpoints/timing.csv").exists():
        print("pending endpoint timing")
    else:
        audit.timing("pair_endpoints/")
    if args.partial and not (TABLE/"residual_parts.csv").exists():
        print("pending residual_parts")
    else:
        audit.verify("residual_parts", "residual_parts_items", "split route condition", ["{method}"], 60)
    for role, size in (("operators", 35), ("capacity", 12)):
        if args.partial and not (TABLE/f"matched_readers_{role}_summary.csv").exists():
            print("pending matched readers", role)
        else:
            audit.ordinary(role, size)
    if args.partial and not (TABLE/"capacity_summary.csv").exists():
        print("pending capacity")
    else:
        audit.capacity()
    if args.partial and not (TABLE/"capacity_effects.csv").exists():
        print("pending capacity effects")
    else:
        audit.capacity_effects()
    audit.alignment(args.partial)
    audit.history(args.partial)
    if args.partial and not (TABLE/"capacity_endpoint/scores.csv").exists():
        print("pending separate observer")
    else:
        audit.capacity_endpoint()
        if args.partial and not (TABLE/"capacity_endpoint/examples.csv").exists():
            print("pending reference transitions")
        else:
            import capacity_outcomes
            capacity_outcomes.main(check=True)
    links()
    print("verified", audit.rows, "item rows and", audit.scores, "accuracies, plus local links and JSON")


if __name__ == "__main__":
    main()
