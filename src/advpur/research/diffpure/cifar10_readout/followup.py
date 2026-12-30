"""Verify the probe cohort control and the exploratory 100/100 substitution."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import report as r

VIEWS = ("raw", "matched100", "first", "train_zero")
SPLITS = ("main500", "all2334", "other500")
PAIRED = ("predictions", "repeat")
COLUMNS = ("ddim20", "strong_single", "strong_target", "strong_guided",
           "matched_single", "matched_target", "matched_guided", "direct100")


def summary(codes):
    y = np.stack([r.hit(codes[k]) for k in r.PRIMARY])
    return dict(clean=int(r.hit(codes["clean"]).sum()),
                **{k: int(a.sum()) for k, a in zip(r.PRIMARY,y,strict=True)},
                avg_pct=round(100*float(y.mean()), 6), all_three=int(y.all(0).sum()))


def contrast(a, b, indices):
    """After minus before. Each decision vector has three rows per original image."""
    left = np.stack([r.hit(a[k]) for k in r.PRIMARY])
    right = np.stack([r.hit(b[k]) for k in r.PRIMARY])
    return dict(gained=int((left & ~right).sum()), lost=int((right & ~left).sum()),
                **r.interval(left.mean(0)-right.mean(0), indices))


def decompose(groups):
    """Strong minus matched. Hold the clean-correct support fixed for the last two counts."""
    rows = []
    for name, records in groups.items():
        ids = r.draws(r.SEEDS[name])
        stages = ("first/probe", "matched100/probe")
        a, b = (r.stage_hits(records, k) for k in stages)
        c, d = (r.stage_hits(records, k, ("clean",))[0] for k in stages)
        clean, total = c.astype(float)-d, a.mean(0)-b.mean(0)
        common = c & d
        row = dict(group=name, common_ids=int(common.sum()), common_decisions=int(common.sum())*3,
                   matched_crossed=int((~b & common).sum()), strong_crossed=int((~a & common).sum()),
                   classes_favoring_matched=sum(int(a[:,j::10].sum() < b[:,j::10].sum()) for j in range(10)))
        for tag, values in (("clean",clean), ("attack",total-clean), ("total",total)):
            row.update({tag+"_"+k:v for k,v in r.interval(values, ids).items()})
        rows.append(row)
    return rows


def transitions(prior, tag, codes, main):
    """Only condition on failures before processing. Reference labels never select the cohort."""
    raw = r.hit(main["clean"]["predictions"]["raw"]["original"])
    failed = raw & ~np.stack([r.hit(main[k]["predictions"]["raw"]["original"]) for k in r.PRIMARY])
    def decisions(key):
        return np.stack([r.hit(codes[key][k]) for k in r.PRIMARY])
    before = decisions("ddim20")
    for key in ("strong","matched"):
        ref, post = (decisions(key+"_"+v) for v in ("target","guided"))
        agree = np.stack([np.array(list(codes[key+"_target"][k])) == np.array(list(codes[key+"_guided"][k]))
                          for k in r.PRIMARY])
        yield dict(prior=prior, field=tag, reference=key, n=int(before.size),
                   target_only=int((ref & ~before).sum()), base_only=int((~ref & before).sum()),
                   agree=int(agree.sum()), gained=int((~before & post).sum()), lost=int((before & ~post).sum()),
                   lost_to_target=int((before & ~post & agree).sum()), eligible=int(failed.sum()),
                   recovered=int((failed & post).sum()), eligible_all=int(failed.all(0).sum()),
                   recovered_all=int((failed & post).all(0).sum()))


def validate(archive, main, protocol):
    sizes = archive["sizes"]
    identity = sizes["identity"]
    if (identity["manifest"] != r.digest(protocol["manifest"]) or identity["alternate"]["count"] != 500
            or tuple(identity["stages"]) != VIEWS or tuple(identity["cohorts"]) != SPLITS):
        raise ValueError("Probe sensitivity protocol changed")
    for prior in r.SETS[1:]:
        parent = protocol["evaluation"][prior]["identity"]
        other = archive["replacement"][prior]
        matched = other["identity"]["settings"]
        if (other["identity"]["parent"] != r.digest(parent)
                or matched["identity"]["settings"] != dict(parent["reader"]["identity"]["settings"], condition=100)
                or matched["field"] != parent["reader"]["field"]
                or matched["targets"] != parent["reader"]["targets"]):
            raise ValueError("The controlled reference comparison changed more than intended")
        cohorts = sizes["records"][prior]
        for stage in VIEWS:
            if cohorts["heads"]["main500"][stage] != parent["heads"][stage]:
                raise ValueError("Changed primary probe")
        for route in r.ROUTES[:4]:
            source = main[prior][route]
            if any(cohorts["predictions"][route]["main500"][stage] != source["predictions"][stage]["probe"]
                   for stage in VIEWS):
                raise ValueError("Primary decision replay mismatch")
            for tag in PAIRED:
                item = other["records"][route][tag]
                pred = item["decisions"]
                if (pred["ddim20"] != source[tag]["ddim20"]["original"]
                        or any(pred["strong_"+name] != source[tag]["shared_guided"][key]
                               for name,key in (("single","single"),("target","target"),("guided","original")))):
                    raise ValueError("Original MLP or DDIM replay changed")
                for key in ("ddim20","strong_guided","matched_guided"):
                    row = item["quality"][key]
                    if row["correct"] != r.hit(pred[key]).sum():
                        raise ValueError("Unpaired image summary")
                    if tag == "predictions" and key != "matched_guided":
                        stage = "ddim20" if key == "ddim20" else "shared_guided"
                        original = next(v for v in source["quality"] if v["stage"] == stage)
                        if any(row[k] != original[k] for k in ("rmse","ssim","edge_cos")):
                            raise ValueError("Main image statistics changed")


def tables(archive, main, protocol):
    validate(archive, main, protocol)
    sizes, matched, deltas, paired_counts = [], [], [], []
    for prior in r.SETS[1:]:
        ids = r.draws(r.SEEDS[prior])
        clean = archive["sizes"]["records"][prior]["predictions"]
        for stage in VIEWS:
            codes = {tag: {key: clean[key][tag][stage] for key in r.ROUTES[:4]} for tag in SPLITS}
            for tag in SPLITS:
                sizes.append(dict(prior=prior, stage=stage, cohort=tag, **summary(codes[tag]),
                                  **contrast(codes[tag], codes["main500"], ids)))
        paired = archive["replacement"][prior]["records"]
        for tag in PAIRED:
            codes = {k:{route:obj[tag]["decisions"][k] for route,obj in paired.items()} for k in COLUMNS[:-1]}
            codes["direct100"] = {route:main[prior][route][tag]["matched100"]["original"] for route in paired}
            paired_counts.extend(transitions(prior, tag, codes, main[prior]))
            for key in COLUMNS:
                row = dict(prior=prior, field=tag, view=key, **summary(codes[key]))
                for col in ("rmse","ssim","edge_cos"):
                    row[col] = (sum(paired[k][tag]["quality"][key][col] for k in r.PRIMARY)/3
                                if key in ("ddim20","strong_guided","matched_guided") else None)
                matched.append(row)
            for a,b in (("matched_target","strong_target"), ("matched_guided","strong_guided"),
                        ("matched_guided","ddim20"), ("matched_guided","direct100"),
                        ("matched_target","matched_single"), ("matched_guided","matched_target")):
                deltas.append(dict(prior=prior, field=tag, after=a, before=b, **contrast(codes[a],codes[b],ids)))
    _, groups = r.groups_from_archive(main)
    return dict(probe_sizes=sizes, matched_reference=matched, matched_differences=deltas,
                matched_transitions=paired_counts, decomposition=decompose(groups))


def export():
    from ....common.artifacts import atomic_json, file_hash
    from . import evaluate as ev, protocol as p
    root = p.output(p.config())
    protocol = r.read(r.OUT/"protocol.json")
    manifest = protocol["manifest"]
    sizes = ev.recover(root, "sensitivity", manifest)
    replacement = {}
    for prior in r.SETS[1:]:
        folder = root/prior/"matched_reference"
        source = protocol["evaluation"][prior]["identity"]
        info = ev.recover(folder, "identity", source)
        if file_hash(folder/"reader.pt") != info["settings"]["sha256"]:
            raise ValueError("Changed matched reference checkpoint")
        replacement[prior] = dict(identity=info, records={k:ev.recover(folder, k, info) for k in r.ROUTES[:4]})
    archive = dict(sizes=sizes, replacement=replacement, post_hoc="replacement", reporter=r.text_hash(Path(__file__)))
    result = tables(archive, r.read(r.OUT/"records.json"), protocol)
    for name, rows in result.items():
        (r.OUT/(name+".csv")).write_text(r.encode(rows), encoding="utf-8", newline="")
    atomic_json(r.OUT/"sensitivity.json", dict(digest=r.digest(archive), data=archive))
    verify()


def verify():
    bundle = r.read(r.OUT/"sensitivity.json")
    if bundle["digest"] != r.digest(bundle["data"]) or bundle["data"]["reporter"] != r.text_hash(Path(__file__)):
        raise ValueError("Supplement digest mismatch")
    result = tables(bundle["data"], r.read(r.OUT/"records.json"), r.read(r.OUT/"protocol.json"))
    for name, rows in result.items():
        if (r.OUT/(name+".csv")).read_text(encoding="utf-8") != r.encode(rows):
            raise ValueError("Failed to reproduce "+name)
    print("Supplement checked:", len(result), "tables,", sum(map(len, result.values())), "rows.")
