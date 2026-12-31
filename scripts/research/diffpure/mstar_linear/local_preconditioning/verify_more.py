"""Independent CPU audit of the development interventions and auxiliary experiments."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[5]/"docs/research/diffpure/mstar_linear/local_preconditioning/results"


def record(name):
    return json.loads((BASE/name).read_text(encoding="utf8"))


def rows(name):
    path = BASE/name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def digest(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()


def match(a, b, atol=1e-6):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=atol, rtol=1e-6)


def step_checks():
    spec = record("steps/protocol.json")
    pilot = record("pilot/protocol.json")["common"]
    assert spec["purpose"] == "development" and spec["chips"] == digest(pilot["ids"])
    assert spec["n"] == pilot["n"] == 100 and spec["fields"] == pilot["fields"]
    macro = {r["run"]: r for r in rows("pilot/macro.csv")}
    for variant in spec["methods"]:
        data = rows("steps/"+variant+".csv")
        assert [int(r["step"]) for r in data] == list(range(1, 21))
        for r in data:
            match(r["total"], sum(float(r[k]) for k in ("clean", "remaining", "cross")), .001)
            match(r["total"], sum(float(r[k]) for k in ("mean_error", "scale_error", "alignment_error")), .001)
        end = macro[variant+"_120"]
        for k, metric in (("total", "mse"), ("accuracy", "origin"), ("clean_accuracy", "clean"),
                          ("remaining", "residual"), ("cross", "cross"), ("ssim", "ssim")):
            match(data[-1][k], end[metric], .001 if metric in ("mse", "residual", "cross") else 1e-6)
    print("validated step decompositions and endpoints", len(spec["methods"]))


def oracle_checks():
    ref = record("pilot/protocol.json")
    dev, meta = ref["common"], record("oracle/protocol.json")
    assert meta["scope"] == "oracle_validation_only" and meta["ids"] == digest(dev["ids"])
    assert meta["field"] == dev["fields"] and meta["ema"] == ref["runs"]["paired_120"]["weights"]
    assert all(key.startswith("val/") for key in dev["ids"])
    data = rows("oracle/samples.csv")
    base = [r for r in data if r["case"] == "original"]
    cached = [r for r in rows("pilot/chips.csv.gz") if r["run"] == "paired_120" and r["group"] != "clean"]
    assert len(base) == len(cached) == meta["n"] == 100
    assert all(r["prediction"] == c["resnet18"] for r, c in zip(base, cached, strict=True))
    summaries = rows("oracle/summary.csv")
    assert len(data) == len(summaries)*len(base) == 800
    for row in summaries:
        part = [r for r in data if r["case"] == row["case"]]
        assert [int(r["index"]) for r in part] == list(range(100))
        assert [int(r["label"]) for r in part] == dev["labels"]
        assert all(int(r["correct"]) == (r["prediction"] == r["label"]) for r in part)
        previous = np.array([int(r["correct"]) for r in base])
        correct = np.array([int(r["correct"]) for r in part])
        match([row[k] for k in ("correct", "fixed", "lost")],
              [correct.sum(), (correct > previous).sum(), (correct < previous).sum()])
        for key in set(row)-{"case", "n", "correct", "fixed", "lost"}:
            match(row[key], np.mean([float(r[key]) for r in part]))
    print("verified all", len(summaries), "validation-only interventions")


def external_checks():
    path = "external_120/"
    meta, table = record(path+"protocol.json"), rows(path+"tiles.csv")
    index = {}
    for key in rows(path+"fidelity.csv"):
        ds, mode, method, loc = [key[k] for k in ("dataset", "mode", "method", "location")]
        subset = [r for r in table if (r["dataset"], r["mode"], r["method"]) == (ds, mode, method)]
        assert [int(r["index"]) for r in subset] == list(range(meta[ds]["n"]))
        assert sum(r["central"] == "0" for r in subset) == meta[ds]["off_center"]
        if loc != "all":
            subset = [r for r in subset if int(r["central"]) == (loc == "central")]
        assert len(subset) == int(key["n"]) > 0
        for metric in ("rmse", "ssim", "bright_iou", "edge_cos"):
            values = np.array([float(r[metric]) for r in subset])
            match(values.mean(), key[metric])
            if loc == "all":
                index[ds, mode, method, metric] = values
    for row in rows(path+"changes.csv"):
        ds, mode, method, metric = [row[k] for k in ("dataset", "mode", "method", "metric")]
        diffs = index[ds, mode, method, metric]-index[ds, mode, "direct", metric]
        match(diffs.mean(), row["delta"])
        assert int(row["improved"]) == ((diffs < 0) if metric == "rmse" else (diffs > 0)).sum()
    print("verified external image measures", list(meta))


def adaptive_checks():
    data, meta = rows("adaptive/scores.csv"), record("adaptive/protocol.json")
    ref = record("test/protocol.json")
    n = meta["count"]
    assert meta["ids"] == digest(ref["common"]["ids"])
    if meta.get("status") == "stopped_by_request":
        assert n == 50 and meta["planned_count"] == 200 and meta["completed"] == {"direct": 60, "paired": 50}
        assert meta["matched_ids"] == digest(ref["common"]["ids"][:n])
        assert meta["scores_sha256"] == hashlib.sha256((BASE/"adaptive/scores.csv").read_bytes()).hexdigest()
        print("user-stopped evaluation, descriptive matched subset only", n)
    else:
        assert n == 200
    assert meta["draws"] == meta["recipe"]["eot"] == 4 and meta["recipe"]["steps"] == 10
    assert meta["steps"] == 20 and meta["level"] == 120 and meta["recipe"]["target"] == "full_defense"
    assert meta["fixed"] == ref["common"]["groups"]["resnet18/pgd_8_255"]
    assert len(data) == len(meta["methods"])*3*meta["count"]
    summaries = rows("adaptive/summary.csv")
    assert len(summaries) == 3*len(meta["methods"])
    for row in summaries:
        method, group = row["model"], row["condition"]
        assert meta["methods"][method] == ref["runs"][method+"_120"]["weights"]
        subset = [r for r in data if r["method"] == method and r["condition"] == group]
        assert [int(r["index"]) for r in subset] == list(range(n)) and int(row["n"]) == n
        assert [int(r["label"]) for r in subset] == ref["common"]["labels"][:n]
        assert all(0 <= float(r["linf"]) <= 8/255+2e-6 and 0 <= int(r["correct_draws"]) <= 4 for r in subset)
        if group == "clean":
            assert all(float(r["linf"]) == 0 for r in subset)
        match(row["single_draw"], np.mean([r["first"] == r["label"] for r in subset]))
        match(row["expected_single"], np.mean([int(r["correct_draws"])/4 for r in subset]))
        match(row["mean_logits"], np.mean([r["mean_logits"] == r["label"] for r in subset]))
        match(row["ssim"], np.mean([float(r["mean_ssim"]) for r in subset]))
    print("verified complete-chain scores", len(data))


def probes_checks():
    source = record("pilot/protocol.json")
    entry = record("probes/protocol.json")
    assert entry["field"] == source["common"]["fields"] and entry["split"] == "pilot"
    assert entry["ids"] == digest(source["common"]["ids"])
    table, summaries = rows("probes/samples.csv"), rows("probes/summary.csv")
    assert len(table) == 100*len(summaries)
    for summary in summaries:
        method = summary["model"]
        assert entry["weights"][method] == source["runs"][method+"_120"]["weights"]
        cases = [r for r in table if r["model"] == method]
        base = [r for r in cases if r["case"] == "none"]
        chosen = [r for r in cases if r["case"] == summary["case"]]
        assert [int(r["index"]) for r in chosen] == list(range(100))
        assert [int(r["label"]) for r in chosen] == source["common"]["labels"]
        hit = lambda part: np.array([r["pred"] == r["label"] for r in part])
        a, b = hit(base), hit(chosen)
        match([summary[k] for k in ("hit", "fixed", "lost", "clean")],
              [b.sum(), (~a & b).sum(), (a & ~b).sum(), sum(r["clean_pred"] == r["label"] for r in chosen)])
        for k in set(summary)-{"model", "case", "n", "hit", "fixed", "lost", "clean"}:
            match(summary[k], np.mean([float(r[k]) for r in chosen]))
    print("verified", len(summaries), "frozen-network validation comparisons")


def mechanism_checks():
    table = rows("mechanism/chips.csv")
    meta = record("mechanism/protocol.json")
    assert meta["test"] == record("test/protocol.json")["details"]
    aggregate = {r["model"]: r for r in rows("mechanism/routes.csv") if r["group"] == "all"}
    original = {r["run"][:-4]: r for r in rows("test/macro.csv")}
    by_vehicle = rows("mechanism/vehicles.csv")
    for key in meta["methods"]:
        samples = [r for r in table if r["model"] == key]
        assert [int(r["index"]) for r in samples] == list(range(200))
        data = {k: np.array([float(s[k]) for s in samples]) for k in set(samples[0])-{"model", "label", "index"}}
        for col, values in data.items():
            match(aggregate[key][col], values.mean())
        match(data["alignment_change"], data["amplitude_part"]+data["correlation_part"])
        match(data["fixed"]-data["lost"], data["delta_acc"])
        match(data["hit"].mean(), original[key]["origin"])
        match((data["output_mean"]+data["output_detail"]).mean(), original[key]["residual"], .001)
        for k in ("mean", "detail"):
            match(aggregate[key][k+"_slope"], data[k+"_dot"].sum()/data["input_"+k].sum())
        subset = [v for v in by_vehicle if v["model"] == key]
        assert len(subset) == 10
        for j, group in enumerate(subset):
            mask = np.arange(200) % 10 != j
            match(data["delta_acc"][mask].mean(), group["omit_acc"])
            match(data["delta_ssim"][mask].mean(), group["omit_ssim"])
    print("verified decomposition and leave-one-vehicle-out summaries", len(aggregate))


def component_checks():
    from itertools import permutations
    meta = record("components/protocol.json")
    ref = record("pilot/protocol.json")
    assert meta["split"] == "pilot" and meta["ids"] == digest(ref["common"]["ids"])
    data = rows("components/readouts.csv")
    entries = rows("components/summary.csv")
    assert len(data) == len(entries)*800 and len(entries) == 10
    saved = rows("pilot/chips.csv.gz")
    for entry in entries:
        method, shift = entry["model"], entry["shift"]
        samples = [r for r in data if r["model"] == method and r["shift"] == shift]
        assert len(samples) == 800 and meta["inputs"][method]["weights"] == ref["runs"][method+"_120"]["weights"]
        metrics = {}
        for mask in range(8):
            part = [r for r in samples if int(r["mask"]) == mask]
            assert [int(r["index"]) for r in part] == list(range(100))
            assert [int(r["label"]) for r in part] == ref["common"]["labels"]
            hit = np.array([r["pred"] == r["label"] for r in part])
            assert hit.sum() == int(entry["correct_"+str(mask)])
            if mask in (0, 7):
                endpoint = [r for r in saved if r["run"] == method+"_120" and (r["group"] == "clean") == (mask == 0)]
                assert [s["pred"] for s in part] == [r["resnet18"] for r in endpoint]
            metrics[mask] = np.array([hit.mean(), np.mean([float(r["margin"]) for r in part])])
        # Enumerate the 6 orders independently of the implementation's factorial formula.
        decomposition = np.zeros((3, 2))
        for order in permutations(range(3)):
            mask = 0
            for j in order:
                next_mask = mask | (1 << j)
                decomposition[j] += (metrics[mask]-metrics[next_mask])/6
                mask = next_mask
        for j, name in enumerate(meta["bit_order"]):
            match([entry[name+"_accuracy_drop"], entry[name+"_margin_drop"]], decomposition[j])
    print("verified paired clean-output diagnostics and their six permutations", len(entries))


def region_checks(which):
    prefix = "regions/"+which
    meta = record(prefix+".json")
    data, table = rows(prefix+"_chips.csv"), rows(prefix+".csv")
    assert meta["bounds"] == record("regions/mstar.json")["bounds"]
    if which == "mstar":
        assert meta["inputs"] == record("test/protocol.json")["details"]
    totals = {}
    for row in table:
        ds, mode, region = [row[k] for k in ("dataset", "mode", "region")]
        part = [r for r in data if (r["dataset"], r["mode"], r["region"]) == (ds, mode, region)]
        n = int(row["n"])
        assert [int(r["index"]) for r in part] == list(range(n))
        w, a, b = [np.array([float(r[k]) for r in part]) for k in ("weight", "direct", "paired")]
        match(w.mean(), row["coverage"])
        match((b-a).mean(), row["contribution"])
        assert (w > 0).sum() == int(row["tiles_with_pixels"])
        if w.mean() > 0:
            match([a.sum()/w.sum(), b.sum()/w.sum(), (b-a).sum()/w.sum()], [row[k] for k in ("direct", "paired", "delta")])
        samples = np.random.default_rng(meta["bootstrap_seed"]).integers(n, size=(meta["bootstrap"], n))
        match(np.quantile((b-a)[samples].mean(1), [.025, .975]), [row["low"], row["high"]])
        family = "sd" if region in ("low", "middle", "high") else "boxes"
        for name, x in (("support", w), ("direct", a), ("paired", b)):
            key = (ds, mode, family, name)
            totals[key] = totals.get(key, 0)+x
    for (ds, mode, family, name), values in totals.items():
        if name == "support":
            match(values, np.ones(len(values)))
        elif which == "mstar":
            source = "test/clean.csv" if mode == "clean" else "test/macro.csv"
            ref = next(r for r in rows(source) if r["run"] == name+"_120")
            match(values.mean(), ref["ssim"], 3.e-6)
        else:
            ref = [float(r["ssim"]) for r in rows("external_120/tiles.csv") if
                   (r["dataset"], r["mode"], r["method"]) == (ds, mode, name)]
            match(values, ref, 3.e-6)
    print("verified pixel support, paired intervals and SSIM sums", which)


def contrast_checks():
    meta = record("contrast/selection.json")
    ref = record("pilot/protocol.json")["common"]
    assert meta["split"] == "pilot" and meta["ids"] == digest(ref["ids"]) and meta["field"] == ref["fields"]
    samples = rows("contrast/samples.csv")
    summaries = rows("contrast/summary.csv")
    assert len(samples) == 2600 and len(summaries) == 26
    candidates = []
    original, = [r for r in summaries if r["model"] == "direct" and r["case"] == "none"]
    for summary in summaries:
        group = [r for r in samples if all(r[k] == summary[k] for k in ("model", "case", "strength"))]
        assert [int(r["index"]) for r in group] == list(range(100))
        assert [int(r["label"]) for r in group] == ref["labels"]
        assert int(summary["hit"]) == sum(r["label"] == r["pred"] for r in group)
        assert int(summary["clean"]) == sum(r["label"] == r["clean_pred"] for r in group)
        for k in set(summary)-{"model", "case", "strength", "n", "hit", "clean", "fixed", "lost"}:
            match(summary[k], np.mean([float(r[k]) for r in group]))
        if (summary["model"] == "direct" and summary["case"] == "preserve" and int(summary["hit"]) >= 93
                and int(summary["clean"]) >= 98 and float(summary["ssim"])-float(original["ssim"]) >= .02
                and float(summary["rmse"]) < float(original["rmse"])
                and all(float(summary[k]) >= float(original[k]) for k in ("bright_iou", "edge_cos"))):
            candidates.append(summary)
    chosen = max(candidates, key=lambda r: float(r["ssim"])) if candidates else None
    assert meta["strength"] == (float(chosen["strength"]) if chosen else None)
    print("verified contrast-preservation comparison and selection", meta["strength"])


def transport_checks():
    settings = record("transport/protocol.json")
    assert settings["test"] == record("test/protocol.json")["details"]
    records = rows("transport/chips.csv")
    rows_by_step = rows("transport/per_step.csv")
    slopes = {(r["model"], r["group"]): r["mean_slope"] for r in rows("mechanism/routes.csv")}
    summaries = rows("transport/summary.csv")
    assert len(summaries) == 20
    for summary in summaries:
        method, group = summary["model"], summary["group"]
        match(summary["observed"], slopes[method, group])
        match(float(summary["other"])+1., summary["observed"])
        match(float(summary["origin"])+float(summary["explicit_mean"]), 1.)
        if group != "all":
            continue
        values = [r for r in rows_by_step if r["model"] == method]
        assert [int(r["level"])-1 for r in values] == settings["grid"]
        match(sum(float(r["value"]) for r in values[:10]), summary["early"])
        match(sum(float(r["value"]) for r in values[10:]), summary["late"])
        match(values[-1]["value"], summary["final"])
        part = [r for r in records if r["model"] == method]
        assert [int(r["index"]) for r in part] == list(range(200))
        energy = sum(float(r["energy"]) for r in part)
        for metric, column in (("origin", "initial"), ("early", "early"), ("late", "late"), ("observed", "dot")):
            match(summary[metric], sum(float(r[column]) for r in part)/energy)
        for r in part:
            match(r["energy"], sum(float(r[k]) for k in ("initial", "early", "late")))
    print("verified DDIM expansion of block means", len(summaries))


def field_checks():
    specs = record("fields/protocol.json")
    data = rows("fields/chips.csv")
    table = rows("fields/summary.csv")
    assert len(table) == 15 and len(data) == 15*200
    refs = {}
    for i, name in enumerate(("test", "repeat")):
        meta = record(name+"/protocol.json")
        assert meta["details"] == specs[name] and meta["common"]["fields"] == specs["fields"][i]
        for item in rows(name+"/macro.csv"):
            run = item["run"][:-4]
            for target, metric in (("response", "residual"), ("fixed", "mse")):
                refs.setdefault((run, target), []).append(float(item[metric]))
        for item in rows(name+"/structure.csv"):
            if item["group"] == "clean":
                refs.setdefault((item["run"][:-4], "clean"), []).append(float(item["mse"]))
    index = {}
    for row in table:
        key = row["model"], row["target"]
        part = [r for r in data if (r["model"], r["target"]) == key]
        assert [int(v["index"]) for v in part] == list(range(200))
        vals = {k: np.array([float(r[k]) for r in part]) for k in set(part[0])-{"model", "target", "index"}}
        for metric, v in vals.items():
            match(row[metric], v.mean())
        match(vals["changing"]+vals["shared"], vals["total"])
        match(row["total"], np.mean(refs[key]), .0005)
        for m in ("changing", "shared"):
            match(vals[m], vals["mean_"+m]+vals["detail_"+m])
        index[key] = vals
    b = specs["bootstrap"]
    draw = np.random.default_rng(b["seed"]).integers(20, size=(b["samples"], 200))*10+np.arange(200)%10
    for row in rows("fields/intervals.csv"):
        first, second = (index[row[k], row["target"]][row["metric"]] for k in ("first", "second"))
        diff = second-first
        match([diff.mean(), *np.quantile(diff[draw].mean(1), [.025, .975])],
              [row[k] for k in ("delta", "low", "high")])
    print("verified both noise fields and independent single-field totals")


if __name__ == "__main__":
    if (BASE/"fields/protocol.json").exists():
        field_checks()
    if (BASE/"transport/protocol.json").exists():
        transport_checks()
    if (BASE/"contrast/selection.json").exists():
        contrast_checks()
    for source in ("mstar", "external"):
        if (BASE/("regions/"+source+".json")).exists():
            region_checks(source)
    if (BASE/"components/protocol.json").exists():
        component_checks()
    if (BASE/"probes/protocol.json").exists():
        probes_checks()
    if (BASE/"mechanism/protocol.json").exists():
        mechanism_checks()
    step_checks()
    oracle_checks()
    if (BASE/"external_120/protocol.json").exists():
        external_checks()
    if (BASE/"adaptive/protocol.json").exists():
        adaptive_checks()
