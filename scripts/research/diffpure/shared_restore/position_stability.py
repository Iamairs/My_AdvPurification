"""Separate changes to position consistency, accuracy and the error of the pair midpoint."""
import argparse

import numpy as np

import diagnose_transfer
import paired_position_table as placed
import tables


run, s = placed.run, placed.s
STATES = ("right", "wrong", "mixed", "none")


def characterize(labels, views, reader):
    """First position is the origin. Each other position forms one pair with that origin."""
    if len(views) != 4 or labels.ndim != 1 or views[0]["rms"].any():
        raise ValueError("Require one origin and three alternative positions")
    pred, err, diff = (np.stack([v[k] for v in views]) for k in (reader, "rmse", "rms"))
    if (pred.shape != (4, len(labels)) or err.shape != pred.shape or diff.shape != pred.shape
            or not np.isfinite([pred, err, diff]).all() or not np.isin(pred, np.arange(10)).all()
            or np.any(err < 0) or np.any(diff < 0)
            or np.any(diff > err+err[0]+1e-4) or np.any(diff < abs(err-err[0])-1e-4)):
        raise ValueError("Inconsistent distances or predictions")
    hit = pred == labels
    fixed = (pred == pred[0]).all(0)
    # Stable correct, stable wrong, sometimes correct, changing but always wrong.
    outcomes = dict(right=hit.all(0), wrong=fixed & ~hit[0], mixed=~fixed & hit.any(0), none=~fixed & ~hit.any(0))
    if not np.all(sum(x.astype(int) for x in outcomes.values()) == 1):
        raise ValueError("Position outcomes are not a partition")
    pair_mse = .5*(err[0]**2+(err[1:]**2).mean(0))
    spread = .25*(diff[1:]**2).mean(0)
    midpoint = pair_mse-spread
    if np.min(midpoint) < -1e-4:
        raise ValueError("Impossible midpoint error")
    return dict(**outcomes, fixed=fixed, origin=hit[0], pair_mse=pair_mse, spread=spread, midpoint=midpoint)


def handoff(events, states, kind):
    """Count only the SAME instances with all four semantic decisions correct."""
    semantic = events["all_semantic"]
    eligible = events["damaged" if kind == "test" else "wrong_input"]
    common = semantic & eligible
    if np.any(events["all_joint"] != (eligible & states["right"] & events["all_five"])):
        raise ValueError("Inconsistent joint event")
    summary = dict(semantic=semantic, eligible=eligible, common=common,
                   **{k: common & states[k] for k in STATES},
                   all_five=common & events["all_five"], joint=common & events["all_joint"],
                   joint_without_all_semantic=~semantic & events["all_joint"])
    return {k: int(v.sum()) for k, v in summary.items()}


def conditional_quality(raw, views, events, states, kind):
    """Where do faithfulness conditions fail among four correct semantic AND image decisions?"""
    keys = ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")
    eligible = events["damaged" if kind == "test" else "wrong_input"]
    common = events["all_semantic"] & eligible
    delta = np.stack([(1 if k == "ssim" else -1)*np.stack([v[k]-raw[k] for v in views]) for k in keys])
    if delta.shape != (5, 4, len(common)) or not np.isfinite(delta).all():
        raise ValueError("Incomplete paired quality measurements")
    positive = delta > 0
    all_views = positive.all(1)
    if not np.array_equal(all_views.all(0), events["all_five"]):
        raise ValueError("Five-criterion mismatch")
    rows = []
    for group, mask in (("right", common & states["right"]), ("wrong", common & states["wrong"])):
        n = int(mask.sum())
        for j, k in enumerate(keys):
            four = all_views[j]
            other = np.delete(all_views, j, axis=0).all(0)
            rows.append(dict(group=group, metric=k, support=n,
                origin=int((positive[j, 0] & mask).sum()), four=int((four & mask).sum()),
                four_worse=int(((delta[j] < 0).all(0) & mask).sum()),
                only_missing=int((other & ~four & mask).sum()),
                mean_gain=round(float(delta[j][:, mask].mean()), 8) if n else ""))
    return rows


def cross_sources(labels, original, block, name, scores=None):
    """Hold the clean specimen and the readers fixed while changing which input they both receive."""
    sources = ("res8_pgd", "mob8_pgd")
    packets = {}
    damaged = np.ones(len(labels), dtype=bool)
    known = damaged.copy()
    for rt in sources:
        views = {p: block[(rt, *p)] for p in run.OFFSETS}
        a, b = [placed.exposure(labels, original["clean", "raw"], original[rt, "raw"], views, k, "test")
                for k in ("res", "mob")]
        damaged &= a["damaged"] & b["damaged"]
        known &= a["all_semantic"]
        packets[rt] = dict(res=a["all_correct"], mob=b["all_correct"],
                           both=a["all_correct"] & b["all_correct"], five=a["all_five"],
                           res_five=a["all_joint"], mob_five=b["all_joint"],
                           both_five=a["all_joint"] & b["all_joint"])
    records, paired, gaps = [], [], []
    for group, mask in (("damaged", damaged), ("damaged_semantic", damaged & known)):
        support = int(mask.sum())
        tag = dict(method=name, cohort=group, n=support)
        if support == 0:
            raise ValueError("No matching specimens")
        for rt in sources:
            raw = original[rt, "raw"]
            records.append(dict(**tag, route=rt, rmse=round(float(raw["rmse"][mask].mean()), 6),
                ssim=round(float(raw["ssim"][mask].mean()), 6),
                **{k: int((mask & v).sum()) for k, v in packets[rt].items()}))
            if scores is not None:
                for reader in ("res", "mob"):
                    margins = diagnose_transfer.margins(original["clean", "raw"], raw, scores[rt, name],
                                                        mask, reader)
                    z = scores[rt, name]
                    closer = mask & (z[reader+"_cos"] > raw[reader+"_cos"])
                    if int((mask & (z[reader] == labels)).sum()) != margins["positive"]:
                        raise ValueError("Invalid origin margin")
                    gaps.append(dict(**tag, route=rt, reader=reader, closer=int(closer.sum()),
                        **{k: round(v, 7) for k, v in margins.items()}))
        names, arrays = [], []
        left, right = [packets[k] for k in sources]
        for k in left:
            a, b = left[k][mask], right[k][mask]
            names.append(dict(**tag, metric=k, res_only=int((a & ~b).sum()),
                              mob_only=int((~a & b).sum()), common=int((a & b).sum())))
            arrays.append(100*(a.astype(float)-b))
        paired.extend(tables.effects(names, arrays, tables.paired_weights(labels[mask])))
    return records, paired, gaps


def check_internal(name, ids, block):
    """Bind all eleven direct readouts to frozen inputs and compare the three position routes at the origin."""
    root = s.DOC/"direct"/"paired_position"/name
    cfg, done = [s.read(root/(k+".json")) for k in ("protocol", "complete")]
    last = s.read(s.DOC/"images"/name/"complete.json")
    if (cfg["plan"] != s.json_hash(s.read(run.REGISTERED)) or cfg["images"] != last["protocol"]
            or s.json_hash(cfg) != done["protocol"] or done["scores"] != s.sha(root/"scores.csv")
            or cfg["n"] != len(ids)):
        raise ValueError("Mismatched semantic readout provenance")
    scores = tables.read_rows(root/"scores.csv")
    if [r["route"] for r in scores] != list(run.panels.VIEWS):
        raise ValueError("Different semantic routes")
    y = np.array([label for _, label in ids])
    result = []
    for score in scores:
        rt = score["route"]
        file = root/(rt+".csv")
        rows = tables.read_rows(file)
        if ([(r["sample"], int(r["label"])) for r in rows] != ids
                or any(r["route"] != rt or r["source"] != "low" for r in rows)
                or score["group"] != name or score["source"] != "low" or int(score["n"]) != len(ids)):
            raise ValueError("Unpaired semantic input")
        pred = np.array([int(r["prediction"]) for r in rows])
        cosine = np.array([float(r["cosine"]) for r in rows])
        compare = rt in run.ref.ROUTES["test"]
        if (not np.isin(pred, np.arange(10)).all() or int(score["correct"]) != (pred == y).sum()
                or not np.isfinite(cosine).all() or np.max(abs(cosine)) > 1.00001
                or not np.isclose(cosine.mean(), float(score["cosine"]), atol=1e-6, rtol=0)
                or compare and not np.array_equal(pred, block[rt, 0, 0]["semantic"])):
            raise ValueError("Different semantic output")
        result.append(dict(group=name, route=rt, n=len(ids), correct=int(score["correct"]),
                           position_checked=compare, sha256=s.sha(file)))
    return result


def factors():
    """Contrasts on the four equally trained models, averaging over both settings of the other factor."""
    u, a, t, b = [run.name(k) for k in ("uniform", "anchor", "symmetric", "combined")]
    return {"consistency": {t: .5, b: .5, u: -.5, a: -.5},
            "retain_origin": {a: .5, b: .5, u: -.5, t: -.5},
            "interaction": {b: 1., a: -1., t: -1., u: 1.}}


def summarize(kind):
    dest = run.DEST[kind]
    verified = s.read(dest/"verified.json")
    if (verified["kind"] != kind or verified["code"] != run.code()
            or verified["registered"] != s.sha(run.train.PLAN)
            or any(s.sha(dest/(name+".csv")) != sha for name, sha in verified["tables"].items())):
        raise ValueError("Missing or changed position results")
    if kind == "test":
        groups = ["foundation", "iso_low", run.CONTROL]+[run.name(mode) for mode in run.MODES]
        ids, original = placed.cross.resolve(groups)
    else:
        ids, original = tables.collect(s.DOC/"foundation/items.csv", ("res", "other"), n=413)
    labels = np.asarray([y for _, y in ids])
    weights = tables.paired_weights(labels)
    ref = {(r["method"], r["route"]): r for r in tables.read_rows(dest/"overview.csv")}
    values, totals, tags, columns, transitions = {}, [], [], [], []
    joined, bindings, quality, matched, changes, margins = [], [], [], [], [], []
    for mode in ("low", run.train.CONTROL, *run.MODES):
        old = mode not in run.MODES
        name = run.ref.tag(mode) if old else run.name(mode)
        folder = run.ref.DEST/kind if old else dest
        if verified["outputs"][name] != s.sha(folder/name/"complete.json"):
            raise ValueError("Changed positional input")
        block = placed.old.inspect(kind, mode, ids) if old else placed.inspect(kind, mode, ids)
        if kind == "test":
            if not old:
                bindings.extend(check_internal(name, ids, block))
            for rt in run.ref.ROUTES["test"]:
                z = original[rt, name]
                origin = block[rt, 0, 0]
                if (not np.array_equal(origin["res"], z["res"]) or not np.array_equal(origin["other"], z["mob"])):
                    raise ValueError("Position predictions differ from the original two readers")
            records, effects, gap = cross_sources(labels, original, block, name, scores=original)
            margins.extend(gap)
            matched.extend(records)
            changes.extend(effects)
        for rt in run.ref.ROUTES[kind]:
            reader = "other" if rt == "old" or rt.startswith("mob") else "res"
            views = {p: block[(rt, *p)] for p in run.OFFSETS}
            v = characterize(labels, list(views.values()), reader)
            source = "mob" if rt.startswith("mob") else reader
            events = placed.exposure(labels, original["clean", "raw"], original[rt, "raw"], views, source, kind)
            counts = handoff(events, v, kind)
            joined.append(dict(method=name, route=rt, n=len(labels), **counts))
            if rt != "clean":
                metrics = conditional_quality(original[rt, "raw"], list(views.values()), events, v, kind)
                quality.extend(dict(method=name, route=rt, **r) for r in metrics)
            x = ref[name, rt]
            if (counts["semantic"] != int(x["all_semantic"]) or int(x["all_joint"]) != events["all_joint"].sum()
                    or int(x["n"]) != len(labels) or int(x["all_correct"]) != v["right"].sum()
                    or int(x["changed"]) != (~v["fixed"]).sum() or int(x["correct"]) != v["origin"].sum()
                    or int(x["any_correct"]) != (v["right"] | v["mixed"]).sum()):
                raise ValueError("Disagreement with position summary")
            values[name, rt] = v
            totals.append(dict(method=name, route=rt, n=len(labels),
                **{k: int(d.sum()) if d.dtype == bool else round(float(d.mean()), 8) for k, d in v.items()}))
    for rt in run.ref.ROUTES[kind]:
        for effect, terms in factors().items():
            for metric, sample in values[run.CONTROL, rt].items():
                d = sum(w*values[m, rt][metric] for m, w in terms.items())
                unit = "pp" if sample.dtype == bool else "gray_squared"
                tags.append(dict(route=rt, effect=effect, metric=metric, unit=unit, n=len(labels)))
                columns.append(d*100 if unit == "pp" else d)
        for a, b in run.pairs():
            first, second = values[a, rt], values[b, rt]
            flow = {u+"_to_"+w: int((second[u] & first[w]).sum()) for u in STATES for w in STATES}
            if sum(flow.values()) != len(labels):
                raise ValueError("Lost paired outcomes")
            transitions.append(dict(route=rt, method=a, baseline=b, n=len(labels), **flow))
    results = dict(stability=totals, factors=tables.effects(tags, columns, weights), transitions=transitions)
    results["handoff"] = joined
    results["conditional_quality"] = quality
    if kind == "test":
        results.update(semantic_bindings=bindings, matched_inputs=matched, matched_changes=changes,
                       matched_margins=margins)
    for k, rows in results.items():
        tables.write(dest/(k+".csv"), rows)
    print("verified stability", kind, {k: len(v) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["val", "test"])
    summarize(p.parse_args().split)
