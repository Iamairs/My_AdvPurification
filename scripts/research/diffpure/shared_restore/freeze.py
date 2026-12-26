"""Persist the model and analysis plan before running a reader on any restored test image."""
import argparse
import hashlib
import json

import tables
import choose


ROOT = tables.DOC.parent
INITIAL = "mixed_feature_2611"
BASIS = ("restore", "aux", "feedback", "feature")
SIG = ("continue", "strong", "two", "self", "off", "heavy")
FID = ("path", "self", "off", "region", "soft", "full", "gentle", "unweighted")
ADJUST = {"medium": dict(gain=2., detail=1.5, protect=1., size=5),
          "mild": dict(gain=1.5, detail=1.25, protect=1., size=5)}
PREFIX = {"early": "pair", "none": "off", "self": "self"}


def name(stage, mode, seed=2631, initial=2611):
    return f"{stage}_{mode}_{seed}_from_{initial}"


def expected_runs():
    return [name("signal", k) for k in SIG]+[name("fidelity", k) for k in FID]


def identity(run, stage):
    folder = tables.DOC/stage/run
    step = 6000 if stage == "joint" else 3000
    full = read(folder/"complete.json")
    record = read(folder/f"ema_{step}.json")
    if (full["steps"] != step or record["step"] != step or full["protocol"] != record["protocol"]
            or record["count"] != 24649282):
        raise ValueError(f"Incomplete training run {run}")
    return step, record["parameters"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def exact(path, info):
    if path.exists() and read(path) != info:
        raise ValueError(f"Existing plan differs at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")


def canonical_panel():
    data = read(tables.DOC/"panel/protocol.json")
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def selected(tag):
    root = tables.DOC/"fidelity_comparison"/tag
    raw = {r["route"]: r for r in tables.read_rows(tables.DOC/"foundation/scores.csv") if r["method"] == "raw"}
    scores = tables.read_rows(root/"scores.csv")
    if {r["model"] for r in scores} != set(expected_runs()):
        raise ValueError("Missing or unexpected continuation")
    candidates = choose.candidates(scores, raw)
    if len(candidates) != 3*len(expected_runs()):
        raise ValueError("Expect native, mild and medium for all fourteen models")
    result = choose.select(candidates)
    record = read(root/"selection.json")
    if (record["selection"] != hashlib.sha256((ROOT/"验证约定.md").read_bytes()).hexdigest()
            or record["scores"] != hashlib.sha256((root/"scores.csv").read_bytes()).hexdigest()
            or not all(record[k] == v for k, v in result.items())):
        raise ValueError("Unregistered selection")
    return result


def option(code):
    source, _, suffix = code.partition("_")
    if source not in ("pair", "single", "self", "off", "mean", "shuffle"):
        raise ValueError("Unknown observation")
    return dict(source=source, **({"adjust": ADJUST[suffix]} if suffix else {}))


def entry(stage, run, group, scope, variants, extra=()):
    step, key = identity(run, stage)
    return dict(group=group, scope=scope, run=run, parameters=key, step=step,
                methods={k: option(v) for k, v in variants.items()}, extra_fields=list(extra))


def unique(plan):
    names = [e["group"] for e in plan["models"]]
    methods = [m for e in plan["models"] for m in e["methods"]]
    if (len(set(names)) != len(names) or len(set(methods)) != len(methods)
            or not set(plan["secondary"]).issubset(methods)):
        raise ValueError("Overlapping method or input groups")
    compares = {tuple(p) for p in plan["comparisons"]}
    if any(a == b for a, b in compares) or len(compares) != len(plan["comparisons"]):
        raise ValueError("Invalid comparison list")
    return plan


def primary(tag):
    picks = selected(tag)
    panels = [
        entry("joint", "mixed_restore_2611", "reconstruct", "all", {"pixel": "off"}),
        entry("joint", "mixed_aux_2611", "supervise", "all", {"aux": "off"}),
        entry("joint", "mixed_feedback_2611", "feedback", "all", {"feedback": "pair"}),
        entry("joint", INITIAL, "feature", "all", {"feature": "pair", "feature_self": "self"}),
        entry("joint", "color_feature_2611", "synthetic", "all", {"synthetic": "pair"}),
        entry("signal", name("signal", "two"), "signal_early", "all", {"signal_early": "pair"}),
        entry("signal", name("signal", "self"), "signal_low", "all", {"signal_low": "self"}),
        entry("signal", name("signal", "off"), "signal_off", "all", {"signal_off": "off"}),
    ]
    better, hits = picks["primary"], picks["recognition"]
    stage = better["model"].split("_")[0]
    primary_method = better["method"]
    _, _, adjust = primary_method.partition("_")
    def like(key):
        return key+("_"+adjust if adjust else "")
    cond = primary_method.split("_")[0]
    methods = {"integrated": primary_method}
    for other in ("pair", "self", "off", "shuffle", "single"):
        if cond != other:
            methods["swap_"+other] = like(other)
    if adjust:
        methods["unscaled"] = cond
    if hits["model"] == better["model"] and hits["method"] != primary_method:
        methods["recognition"] = hits["method"]
    panels.append(entry(stage, better["model"], "selected", "all", methods))
    if hits["model"] != better["model"]:
        panels.append(entry(hits["model"].split("_")[0], hits["model"], "recognition",
                            "all", {"recognition": hits["method"]}))
    # Keep one network in memory at a time. Compare independently trained conditioning alternatives.
    for arm, source in (("path", "pair"), ("self", "self"), ("off", "off")):
        panels.append(entry("fidelity", name("fidelity", arm), "retr_"+arm, "all",
                            {"trained_"+arm: like(source)}))
    alternatives = list(methods)
    semantic = "integrated" if cond == "pair" else "swap_pair"
    reduced = "integrated" if cond == "self" else "swap_self"
    pairs = [
        ["pair", "ddim"], ["pair", "raw"], ["short", "raw"], ["short", "short_shuffle"],
        ["low_cnn", "input_cnn"], ["spatial", "low_cnn"], ["agree", "spatial"],
        ["boost", "spatial"], ["balanced", "agree"], ["balanced", "boost"],
        ["balanced", "gain_only"], ["balanced", "linear_gain"], ["balanced", "balanced_shuffle"],
        ["balanced", "raw"], ["agree", "raw"], ["balanced", "pair"], ["agree", "pair"],
        ["aux", "pixel"], ["feedback", "aux"], ["feature", "feedback"], ["feature", "feature_self"],
        ["feature", "synthetic"], ["integrated", "raw"], ["integrated", "feature"],
        ["signal_early", "signal_low"], ["signal_early", "signal_off"], ["signal_low", "signal_off"],
        ["integrated", "pixel"], ["integrated", "pair"], ["integrated", "balanced"],
        ["integrated", "agree"], ["integrated", "spatial"], ["trained_path", "trained_self"],
        ["trained_self", "trained_off"], ["trained_path", "trained_off"],
    ]
    for m in alternatives:
        if m not in ("integrated", "recognition"):
            pairs.append(["integrated", m])
    if not any(set(x) == {semantic, reduced} for x in pairs):
        pairs.append([semantic, reduced])
    recognition = "integrated" if hits == better else "recognition"
    if recognition != "integrated":
        pairs += [["recognition", k] for k in ("raw", "integrated", "balanced", "pair")]
    plan = dict(tag="primary", source=tag, choices=picks, primary="integrated", recognition=recognition,
                early=semantic, low=reduced, models=panels,
                groups=["foundation", "controls"]+[p["group"] for p in panels],
                secondary=list(dict.fromkeys(["integrated", recognition, "pixel", semantic, reduced])),
                comparisons=pairs, panel=canonical_panel())
    return unique(plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    args = p.parse_args()
    protocol = primary(args.tag)
    exact(ROOT/"primary.json", protocol)
    print("Selected", protocol["choices"], "groups", protocol["groups"])
