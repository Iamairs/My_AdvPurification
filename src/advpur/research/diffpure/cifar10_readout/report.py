"""Rebuild cross-dataset estimates from class-interleaved predictions, keeping attacks paired."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[5]/"docs/research/diffpure/cifar10_readout"
OUT = DOC/"results"
OLD = DOC.parent/"mstar_linear/cross_attack/results"
PRIMARY = ("pgd_8_255", "fgsm_8_255", "autoattack_8_255")
ROUTES = ("clean", *PRIMARY, "pgd_ce_exact", "pgd_margin_exact")
SETS = ("mstar", "shared", "mirror")
N = 200
DRAWS = 5000
SEEDS = dict(mstar=76092, shared=120230, mirror=120230)
TRUTH = "0123456789"*20
STAGES = ("raw", "blur1", "blur2", "noise100", "wiener", "matched100", "weak",
          "first", "train_zero", "ddim01", "ddim10", "ddim20", "shared_guided")
ADDED = ("q0", "q60", "over100", "matched140", "weak140", "over140", "q140")


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def text_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def hit(code):
    if not isinstance(code, str) or len(code) != N or not set(code) <= set(TRUTH):
        raise ValueError("Expected a prediction for each of the 200 class-interleaved IDs")
    return np.fromiter((a == b for a, b in zip(code, TRUTH, strict=True)), dtype=bool)


def subset_index(protocol):
    return {key: protocol[key] for key in ("dataset", "test_ids", "classes", "manifest")} | {
        "reader": protocol["readers"]["resnet18"], "model": protocol["weights"]["shared"],
        "mlp": protocol["model_readouts"]["shared"]}


def history():
    protocol = read(OLD/"protocol.json")
    before = read(OLD/"predictions.json")
    extra = read(OLD/"supplement_predictions.json")
    verified = read(OLD/"evaluation.json")
    supplement = read(OLD/"supplement.json")
    if (protocol["n"] != N or protocol["dataset"] != "mstar_soc_linear_v1_20261214"
            or digest(protocol) != verified["inputs"] or digest(before) != verified["predictions"]
            or digest(extra) != supplement["prediction_hash"]
            or digest(protocol["ids"]) != protocol["test_ids"]
            or text_hash(OLD/"supplement.csv") != supplement["tables"]["supplement"]):
        raise ValueError("Archived ResNet data or predictions changed")
    records = {}
    for route in ROUTES[:4]:
        key = "resnet18/"+route
        original = before[key]
        entry = {k: original[k] for k in STAGES}
        if route != "clean":
            attack = protocol["groups"][key]["attack"]
            if attack["norm"] != "Linf" or attack["epsilon"] != 8/255:
                raise ValueError("Wrong historical threat")
            supplement_read = extra[key]["read"]
            for k in ("raw", "matched100", "weak", "train_zero", "first", "ddim01"):
                if supplement_read[k] != entry[k]["probe"]:
                    raise ValueError("Readers or alignments changed")
            entry.update({k: {"probe": supplement_read[k]} for k in ADDED})
            entry["offline"] = original["offline"]
        records[route] = entry
    return subset_index(protocol), records


def draws(seed):
    rng = np.random.default_rng(seed)
    return (10*rng.integers(20, size=(DRAWS, N))+np.arange(N)%10).astype(np.int32)


def interval(values, indices, other=None, extra=None):
    """Contrasts sharing images use the same draw. Different datasets use independent draws."""
    if values.shape != (N,) or (other is None) != (extra is None):
        raise ValueError("Invalid per-ID contrast")
    center = values.mean()
    estimates = values[indices].mean(1)
    if other is not None:
        center -= other.mean()
        estimates -= other[extra].mean(1)
    low, high = np.quantile(estimates, [.025, .975])
    return dict(points=round(float(100*center), 6), low=round(float(100*low), 6), high=round(float(100*high), 6))


def stage_hits(records, name, routes=PRIMARY):
    stage, head = name.split("/")
    return np.stack([hit(records[route][stage][head]) for route in routes])


def scores(records):
    metrics = {k+"/probe": (k+"/probe", None) for k in (*STAGES, *ADDED)}
    for k in ("raw", "first", "ddim01", "ddim20", "shared_guided"):
        metrics[k+"/original"] = (k+"/original", None)
    metrics["shared_guided/target"] = ("shared_guided/target", None)
    metrics.update({
        "gain_first": ("first/probe", "raw/probe"),
        "gain_over_noise": ("first/probe", "noise100/probe"),
        "gain_over_matched": ("first/probe", "matched100/probe"),
        "gain_over_weak": ("first/probe", "weak/probe"),
        "gain_calibrated": ("train_zero/probe", "first/probe"),
        "gain_separate_head": ("first/probe", "first/original"),
        "trajectory": ("ddim20/probe", "ddim01/probe"),
        "gain_guidance": ("shared_guided/original", "ddim20/original"),
        "gap_to_reference": ("shared_guided/original", "shared_guided/target"),
        "gain_complete": ("shared_guided/original", "raw/original"),
        "noise_change": ("first/repeat", "first/probe"),
        "response": ("first/probe", "offline/pixel_frozen"),
        "pixel_direction": ("offline/pixel_matched_real", "offline/pixel_matched_frozen"),
        "feature_direction": ("offline/feature_short_actual", "offline/feature_short_frozen"),
    })
    if "repeat_original" in records["clean"]["shared_guided"]:
        metrics.update({
            "repeat_guidance": ("shared_guided/repeat_original", "ddim20/repeat_original"),
            "repeat_change_guided": ("shared_guided/repeat_original", "shared_guided/original"),
            "gain_pairing": ("shared_guided/target", "shared_guided/single"),
            "gain_recalibration": ("train_zero/probe", "mstar_zero/probe"),
        })
    result = {}
    for name, (after, before) in metrics.items():
        post = stage_hits(records, after)
        pre = stage_hits(records, before) if before else np.zeros_like(post)
        result[name] = post.mean(0)-pre.mean(0)
        if before is None and after.split("/")[0] not in ADDED:
            clean = stage_hits(records, after, ("clean",))[0]
            result["clean_"+name] = clean*1.
            result["drop_"+name] = clean-post.mean(0)
            result["all_"+name] = post.all(0)*1.
    return result


def estimates(groups):
    values = {name: scores(groups[name]) for name in SETS}
    ids = {key: draws(seed) for key, seed in SEEDS.items()}
    results = []
    for metric in values["shared"]:
        available = [name for name in SETS if metric in values[name]]
        for name in available:
            v = values[name][metric]
            results.append(dict(metric=metric, group=name, **interval(v, ids[name])))
        for a, b in (("shared", "mstar"), ("mirror", "mstar"), ("mirror", "shared")):
            if b not in available:
                continue
            diff = interval(values[a][metric], ids[a], values[b][metric], ids[b])
            results.append(dict(metric=metric, group=a+"-"+b, **diff))
    return results


def summarized(groups):
    """Separate clean-domain harm from attack-induced error, with no per-attack re-fitting."""
    rows = []
    for name, records in groups.items():
        for stage, heads in records["clean"].items():
            for head, code in heads.items():
                clean = hit(code)
                trials = np.stack([hit(records[r][stage][head]) for r in PRIMARY])
                native = head in ("original", "single", "target", "repeat_original", "repeat_target", "repeat_single")
                reference = hit(records["clean"]["raw"]["original" if native else "probe"])
                row = dict(group=name, stage=stage, head=head, ids=N, clean=int(clean.sum()),
                           **{route: int(v.sum()) for route, v in zip(PRIMARY, trials, strict=True)},
                           avg_pct=round(float(100*trials.mean()), 6), all_three=int(trials.all(0).sum()),
                           lost_clean=int((reference & ~clean).sum()), gained_clean=int((~reference & clean).sum()),
                           clean_to_wrong=int((clean & ~trials).sum()), wrong_to_right=int((~clean & trials).sum()))
                if row["clean"]*3-row["clean_to_wrong"]+row["wrong_to_right"] != trials.sum():
                    raise ValueError("Unbalanced decision counts")
                rows.append(row)
    return rows


def groups_from_archive(cifar):
    stamp, original = history()
    groups = {"mstar": original}
    for prior in SETS[1:]:
        trial = {}
        for name in ROUTES:
            item = cifar[prior][name]
            trial[name] = {k: dict(v) for k, v in item["predictions"].items()}
            if name != "clean":
                trial[name]["offline"] = item["controls"]["first"]
            for stage, repeat in item["repeat"].items():
                trial[name][stage]["repeat"] = repeat["probe"]
                trial[name][stage]["repeat_original"] = repeat["original"]
                if stage == "shared_guided":
                    trial[name][stage]["repeat_target"] = repeat["target"]
                    trial[name][stage]["repeat_single"] = repeat["single"]
        groups[prior] = trial
    return stamp, groups


def subset(groups):
    """Use only raw predictions to define the conditioning event, before any processing."""
    result = []
    for name, records in groups.items():
        raw = hit(records["clean"]["raw"]["original"])
        clean_probe = hit(records["clean"]["raw"]["probe"])
        failed = raw & ~stage_hits(records, "raw/original")
        both = failed & clean_probe & ~stage_hits(records, "raw/probe")
        for key in ("raw/probe", "first/original", "first/probe", "train_zero/probe",
                    "ddim01/probe", "ddim20/original", "shared_guided/target", "shared_guided/original"):
            post = stage_hits(records, key)
            for label, mask in (("base", failed), ("base_and_probe", both)):
                ids = mask.all(0)
                result.append(dict(group=name, cohort=label, view=key, eligible=int(mask.sum()),
                                   correct=int((mask & post).sum()), eligible_all=int(ids.sum()),
                                   correct_all=int((ids & post.all(0)).sum())))
    return result


def classes(groups):
    """Show dependence on individual classes without identifying categories across datasets."""
    rows = []
    for name, records in groups.items():
        for key in ("raw/original", "raw/probe", "matched100/probe", "first/probe", "train_zero/probe",
                    "ddim01/probe", "ddim20/original", "shared_guided/target", "shared_guided/original"):
            clean = stage_hits(records, key, ("clean",))[0]
            post = stage_hits(records, key)
            for c in range(10):
                selection = np.arange(N) % 10 == c
                rows.append(dict(group=name, class_index=c, view=key, n=int(selection.sum()),
                                 clean=int(clean[selection].sum()),
                                 **{k: int(x[selection].sum()) for k,x in zip(PRIMARY, post, strict=True)},
                                 all_three=int(post[:, selection].all(0).sum()),
                                 excluding_class_pct=round(float(post[:, ~selection].mean()*100), 6)))
    return rows


def check_cifar(cifar, manifest):
    if set(cifar) != set(SETS[1:]):
        raise ValueError("Expected the two prespecified priors")
    ids = manifest["test_ids"]
    if (len(set(ids)) != N or digest(ids) != manifest["test"]["ids"]
            or [x.split("/")[1] for x in ids] != manifest["test_classes"]*20
            or manifest["classifier"]["architecture"] != "cifar_resnet18"):
        raise ValueError("Unpaired held-out CIFAR examples")
    for prior, records in cifar.items():
        if set(records) != set(ROUTES):
            raise ValueError("Incomplete CIFAR results")
        clean = records["clean"]["predictions"]
        for route, item in records.items():
            pred = item["predictions"]
            invariant = ("raw", "blur1", "blur2", "noise100", "wiener")
            if (len(pred) != 22 or len(item["repeat"]) != 9
                    or {row["stage"] for row in item["quality"]} != set(pred)
                    or len(item.get("geometry", [])) != (0 if route == "clean" else len(pred))
                    or any(pred[k] != cifar["shared"][route]["predictions"][k] for k in invariant)
                    or pred["raw"]["original"] != manifest["fixed"]["records"][route]["original"]):
                raise ValueError("Fixed input baseline changed")
            for views in (pred, item["repeat"], item.get("controls", {})):
                for heads in views.values():
                    for code in heads.values():
                        hit(code)
            accepted = hit(clean["raw"]["original"]) & ~hit(pred["raw"]["original"])
            for row in item["quality"]:
                stage = row["stage"]
                ok = hit(pred[stage]["original"])
                recovered = accepted & ok
                flags = item["flags"][stage]
                if set(flags) != {"rmse", "ssim", "edge_cos"}:
                    raise ValueError("Unknown image measure")
                masks = {k: np.array(list(code)) == "1" for k, code in flags.items()}
                if any(len(c) != N or set(c)-{"0","1"} for c in flags.values()):
                    raise ValueError("Malformed image flag")
                joint = np.stack(list(masks.values())).all(0)
                counts = dict(n=N, correct=ok.sum(), clean=hit(clean[stage]["original"]).sum(),
                              recovered=recovered.sum(), eligible=accepted.sum(),
                              improved=joint.sum(), strict=(recovered & joint).sum(),
                              recovered_rmse=(recovered & masks["rmse"]).sum(),
                              **{"better_"+k: m.sum() for k,m in masks.items()})
                if any(row[k] != n for k,n in counts.items()):
                    raise ValueError("Image accuracy or recovery disagrees with archived decisions")
            for row in item.get("geometry", []):
                stage = row["stage"]
                left, right = (hit(x[stage]["probe"]) for x in (clean, pred))
                if (left.sum(), right.sum(), (left & ~right).sum()) != (row["clean"],row["correct"],row["crossed"]):
                    raise ValueError("Probe transitions changed")
            for stage, ctrl in item.get("controls", {}).items():
                if ctrl["feature_actual"] != pred[stage]["probe"] or ctrl["feature_frozen"] != ctrl["pixel_frozen"]:
                    raise ValueError("Mismatched counterfactual controls")
            pre, target, post = (pred["ddim20"]["original"], pred["shared_guided"]["target"],
                                 pred["shared_guided"]["original"])
            before, reference, after = map(hit, (pre, target, post))
            agree = np.array(list(post)) == np.array(list(target))
            guide = item["guidance"]
            values = dict(n=N, before=before.sum(), reference=reference.sum(), after=after.sum(),
                          single=hit(pred["shared_guided"]["single"]).sum(), agree=agree.sum(),
                          gained=(~before & after).sum(), lost=(before & ~after).sum(),
                          lost_to_target=(before & ~after & agree).sum(), correct_target_only=(~before & reference).sum(),
                          corrected=(~before & reference & after).sum())
            if values != guide or item["correction"]["gains"] != values["gained"]:
                raise ValueError("Correction accounting changed")


def cifar_tables(records):
    rows = {key: [] for key in ("quality", "projection", "geometry", "guidance", "controls", "readouts")}
    for prior in SETS[1:]:
        for route in ROUTES:
            info = records[prior][route]
            keys = dict(prior=prior, route=route)
            for name in ("quality", "projection", "geometry"):
                rows[name].extend(dict(**keys, **v) for v in info.get(name, []))
            changes = {k: v for k,v in info["correction"].items() if k not in ("n", "gains")}
            rows["guidance"].append(dict(**keys, **info["guidance"], **changes))
            for stage, views in info.get("controls", {}).items():
                rows["controls"].append(dict(**keys, stage=stage, n=N,
                                             **{k: int(hit(v).sum()) for k,v in views.items()}))
            for stage, heads in info["predictions"].items():
                for head, code in heads.items():
                    repeat = info["repeat"].get(stage, {}).get(head)
                    rows["readouts"].append(dict(**keys, stage=stage, head=head, n=N, correct=int(hit(code).sum()),
                                                 repeat=int(hit(repeat).sum()) if repeat else None))
    return rows


def tables(records, manifest):
    check_cifar(records, manifest)
    _, groups = groups_from_archive(records)
    return dict(**cifar_tables(records), summary=summarized(groups), failures=subset(groups), classes=classes(groups),
                comparisons=estimates(groups))


def encode(rows):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def export():
    """Load only complete local results. No GPU work here."""
    from ....common.artifacts import atomic_json, file_hash
    from . import evaluate as ev, protocol as p
    cfg = p.config()
    root = p.output(cfg)
    manifest = p.read(root/"manifest.json")
    if (ev.ROUTES != ROUTES or p.MSTAR != OLD or cfg["cifar_readout"] != manifest["settings"]
            or p.code(*(p.ROOT/k for k in manifest["code"])) != manifest["code"]):
        raise ValueError("Code or protocol changed after evaluation")
    records, details = {}, {}
    for name in SETS[1:]:
        folder = root/name
        identity = ev.recover(folder, "identity", manifest)
        done = p.read(folder/"done.json")
        if (done["stamp"] != digest(identity) or identity["reader"]["sha256"] != file_hash(folder/"reader.pt")
                or identity["reader"] != p.read(folder/"reader.json")):
            raise ValueError("Missing or inconsistent trained readout")
        records[name] = {route: ev.recover(folder, route, identity) for route in ROUTES}
        details[name] = dict(identity=identity, done=done, digests={k: digest(v) for k,v in records[name].items()})
    if details["shared"]["identity"]["fields"] != details["mirror"]["identity"]["fields"]:
        raise ValueError("Priors were not compared with the same Gaussian fields")
    training = p.read(root/"prior/training.json")
    if (training["sha256"] != file_hash(root/"prior/ema.pt")
            or training["sha256"] != details["shared"]["identity"]["reader"]["identity"]["prior"]["sha256"]
            or training["identity"]["training"] != manifest["training"]):
        raise ValueError("Wrong RGB checkpoint")
    body = tables(records, manifest)
    protocol = dict(manifest=manifest, training=training, evaluation=details, history=history()[0],
                    bootstrap=dict(draws=DRAWS, seeds=SEEDS, unit="stratified_image_id", family=list(PRIMARY)),
                    report=text_hash(Path(__file__)), tables={})
    atomic_json(OUT/"records.json", records)
    for name, rows in body.items():
        path = OUT/(name+".csv")
        path.write_text(encode(rows), encoding="utf-8", newline="")
        protocol["tables"][name] = text_hash(path)
    atomic_json(OUT/"protocol.json", protocol)
    verify()


def verify():
    """Recompute all tables from the public, weight-free per-image archive."""
    protocol = read(OUT/"protocol.json")
    records = read(OUT/"records.json")
    manifest = protocol["manifest"]
    if (protocol["history"] != history()[0] or protocol["report"] != text_hash(Path(__file__))
            or protocol["bootstrap"] != dict(draws=DRAWS, seeds=SEEDS, unit="stratified_image_id", family=list(PRIMARY))):
        raise ValueError("Historical comparison or statistics code changed")
    for name, detail in protocol["evaluation"].items():
        if (detail["identity"]["manifest"] != digest(manifest)
                or digest(detail["identity"]) != detail["done"]["stamp"]
                or {k: digest(v) for k,v in records[name].items()} != detail["digests"]):
            raise ValueError("Archive digest mismatch")
    results = tables(records, manifest)
    if set(results) != set(protocol["tables"]):
        raise ValueError("Missing result table")
    for name, rows in results.items():
        path = OUT/(name+".csv")
        if text_hash(path) != protocol["tables"][name] or encode(rows) != path.read_text(encoding="utf-8"):
            raise ValueError("Failed to reproduce "+name)
    print("Recomputed", len(results), "tables,", sum(map(len, results.values())), "rows, 2 x 6 x 200 CIFAR images")
    for row in results["comparisons"]:
        if row["metric"] in ("gain_first","first/probe","gain_guidance","shared_guided/original"):
            print(row["metric"], row["group"], row["points"], row["low"], row["high"])
