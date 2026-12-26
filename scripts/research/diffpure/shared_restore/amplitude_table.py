"""Paired strength-dependent fidelity and recovery, preserving the original image as the sampling unit."""
import argparse
from collections import defaultdict

import numpy as np

import alignment
import amplitude_eval as run
import cross_reader as cross
import joint_evidence
import other_table
import study as s
import tables


METHODS = [run.name(k) for k in run.MODES]
DEST = s.DOC/"amplitude_comparison"


def paired(dest, data, y, keys, percentage):
    weights = tables.paired_weights(y)
    tags, columns, rows = [], [], []
    for tag, values in data:
        for a, b in run.pairs():
            for k in keys:
                change = values[a][k].astype(float)-values[b][k]
                tags.append(dict(**tag, n=len(y), method=a, baseline=b, metric=k,
                                 positive=int((change > 0).sum()), negative=int((change < 0).sum())))
                columns.append(change*100 if k in percentage else change)
    for j in range(0, len(tags), 100):
        rows.extend(tables.effects(tags[j:j+100], columns[j:j+100], weights))
    tables.write(dest/"paired.csv", rows)
    return len(rows)


def condition(y, raw, z, k):
    full, local = alignment.improved(raw, z)
    corrected = (raw[k] != y) & (z[k] == y)
    return dict(correct=z[k] == y, new=corrected, worse=corrected & (z["rmse"] > raw["rmse"]),
                lost=(raw[k] == y) & (z[k] != y), five=full & local, joint=corrected & full & local)


def validation_blocks(folder, ids, method):
    meta, done = [s.read(folder/(k+".json")) for k in ("protocol", "complete")]
    if (meta["method"] != method or meta["code"] != run.code() or meta["plan"] != s.sha(run.train.PLAN)
            or done["protocol"] != s.json_hash(meta) or done["items"] != s.sha(folder/"items.csv")):
        raise ValueError("Invalid development results")
    rows = tables.read_rows(folder/"items.csv")
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["route"], r["method"], int(r["dy"]), int(r["dx"])].append(r)
    keys = {(rt, method, *off) for rt in run.ROUTES for off in run.OFFSETS}
    keys.update((rt, "raw", 0, 0) for rt in run.ROUTES)
    if set(grouped) != keys or len(rows) != done["count"]:
        raise ValueError("Changed development conditions")
    result = {}
    for key, block in grouped.items():
        if [(r["sample"], int(r["label"])) for r in block] != ids:
            raise ValueError("Mismatched development order")
        names = [*tables.METRICS, "res", "other", "linf", "rms"]
        if key[1] != "raw":
            names.append("semantic")
        z = {k: np.array([float(r[k]) for r in block]) for k in names}
        if (max(z["linf"]) > 8.001 or not all(np.isfinite(v).all() for v in z.values())
                or key[2:] == (0, 0) and z["rms"].any()):
            raise ValueError("Invalid image measurement")
        result[key] = z
    return result


def development():
    ids, original = tables.collect(s.DOC/"foundation/items.csv", ("res", "other"), n=413)
    y = np.array([label for _, label in ids])
    values = {}
    for m in METHODS:
        blocks = validation_blocks(run.DEST/m, ids, m)
        for key, z in blocks.items():
            if key in values and any(not np.array_equal(values[key][k], v) for k, v in z.items()):
                raise ValueError("Reference images have changed")
            values[key] = z
    scores, comparisons = [], []
    for rt in run.ROUTES:
        reader = "other" if rt.startswith("old") else "res"
        raw = values[rt, "raw", 0, 0]
        if rt in run.tr.val.ROUTES and not np.array_equal(raw[reader], original[rt, "raw"][reader]):
            raise ValueError("Different input predictions")
        if rt.endswith("_half"):
            full = values[rt[:-5], "raw", 0, 0]
            np.testing.assert_allclose(raw["rmse"], full["rmse"]*.5, atol=2e-5, rtol=0)
        for dy, dx in run.OFFSETS:
            tag = dict(route=rt, reader=reader, dy=dy, dx=dx)
            choices = {}
            for m in METHODS:
                z = values[rt, m, dy, dx]
                marks = condition(y, raw, z, reader)
                measures = {k: z[k] for k in ("rms", *tables.METRICS)}
                choices[m] = dict(**marks, **measures)
                scores.append(dict(**tag, method=m, n=len(ids), before=int((raw[reader] == y).sum()),
                                   semantic=int((z["semantic"] == y).sum()),
                                   **{k: int(v.sum()) for k, v in marks.items()},
                                   **{k: round(float(v.mean()), 8) for k, v in measures.items()},
                                   clean_gate=int((values["clean", m, 0, 0]["res"] == y).sum()) >= 409))
            comparisons.append((tag, choices))
    dest = run.DEST
    tables.write(dest/"scores.csv", scores)
    rates = {"correct", "joint", "five", "lost"}
    count = paired(dest, comparisons, y, ("correct", "joint", "five", "lost", "rmse", "rms"), rates)
    files = {k: s.sha(dest/(k+".csv")) for k in ("scores", "paired")}
    s.paths.write_once(dest/"verified.json", dict(analysis=s.sha(__file__), n=len(y), conditions=len(scores),
                       models={k: s.sha(dest/k/"complete.json") for k in METHODS}, pairs=count, records=files))
    print("verified amplitude development", len(scores), count)


def half_tables(plan, ids):
    folder = run.HALF/"benchmark"
    meta, done = [s.read(folder/(k+".json")) for k in ("protocol", "complete")]
    expected = [s.json_hash(run.half_archive(plan, e)[1]) for e in plan["models"]]
    if (meta["archive"] != expected or meta["experiment"] != s.json_hash(plan) or meta["code"] != run.code()
            or done["protocol"] != s.json_hash(meta) or done["methods"] != ["raw", *METHODS]
            or done["routes"] != [v.replace("8_", "4_") for v in cross.ROUTES[1:]]
            or len(done["hashes"]) != 2*len(done["routes"]) or meta["readers"] != list(cross.NAMES)):
        raise ValueError("Incomplete smaller-strength evaluation")
    prior_ids, prior = other_table.load(s.DOC/"generalization/primary/half")
    if prior_ids != ids:
        raise ValueError("Unmatched input strengths")
    data, heads = {}, {}
    for rt in done["routes"]:
        for k in (rt, rt+"_semantic"):
            if s.sha(folder/(k+".csv")) != done["hashes"][k]:
                raise ValueError("Modified score archive")
        records, block = tables.collect(folder/(rt+".csv"), cross.NAMES, metrics=cross.MEASURES)
        queries, semantics = tables.collect(folder/(rt+"_semantic.csv"), ("prediction",), metrics=())
        if (records != ids or queries != ids or set(block) != {(rt, k) for k in done["methods"]}
                or set(semantics) != {(rt, k) for k in METHODS}):
            raise ValueError("Incomplete paired results")
        raw, old = block[rt, "raw"], prior[rt, "raw"]
        for k in (*cross.NAMES, "rmse", "ssim"):
            if not np.array_equal(raw[k], old[k]):
                raise ValueError(f"Different 4/255 reference {rt} {k}")
        if any(max(z["linf"]) > 8.001 for z in block.values()) or max(raw["linf"]) > 0:
            raise ValueError("Invalid smaller-strength displacement")
        data.update(block)
        heads.update({k: v["prediction"] for k, v in semantics.items()})
    return data, heads


def direct(ids):
    results = {}
    for group in METHODS:
        folder = s.DOC/"direct"/("translation" if group == METHODS[0] else "amplitude")/group
        meta, done = [s.read(folder/(k+".json")) for k in ("protocol", "complete")]
        image = s.read(s.DOC/"images"/group/"protocol.json")
        if (done["protocol"] != s.json_hash(meta) or done["scores"] != s.sha(folder/"scores.csv")
                or meta["images"] != s.json_hash(image)):
            raise ValueError("Unmatched internal predictions")
        for r in tables.read_rows(folder/"scores.csv"):
            rt = r["route"]
            rows = tables.read_rows(folder/(rt+".csv"))
            pred = np.array([int(x["prediction"]) for x in rows])
            if (r["source"] != "low" or [(x["sample"], int(x["label"])) for x in rows] != ids
                    or int((pred == np.array([v for _, v in ids])).sum()) != int(r["correct"])):
                raise ValueError("Changed direct readout")
            results[rt, group] = pred
    return results


def true_recovery(y, clean, raw, z, reader):
    v = joint_evidence.own_events(y, clean, raw, z, reader)
    a = v["repaired"]
    return dict(**v, worse=a & (z["rmse"] > raw["rmse"]), lost=(raw[reader] == y) & (z[reader] != y))


def summarize():
    plan = run.plan()
    if plan != s.read(run.REGISTERED):
        raise ValueError("Different scale controls")
    ids, full = cross.resolve(["foundation", *METHODS])
    y = np.array([label for _, label in ids])
    clean = full["clean", "raw"]
    low, heads = half_tables(plan, ids)
    heads.update(direct(ids))
    overview, individual, comparisons = [], [], []
    for level, dataset in ((8, full), (4, low)):
        for attack in cross.ATTACKS:
            tag = dict(level=level, attack=attack)
            choices = {}
            for m in METHODS:
                obs = {}
                for reader in cross.NAMES:
                    rt = f"{reader}{level}_{attack}"
                    raw, z = dataset[rt, "raw"], dataset[rt, m]
                    flag = true_recovery(y, clean, raw, z, reader)
                    obs[reader] = flag
                    individual.append(dict(**tag, method=m, reader=reader, n=len(y),
                                           semantic=int((heads[rt, m] == y).sum()),
                                           **{k: int(a.sum()) for k, a in flag.items()},
                                           **{k: round(float(z[k].mean()), 7) for k in tables.METRICS}))
                r = obs["res"]
                rt = f"res{level}_{attack}"
                raw, z = dataset[rt, "raw"], dataset[rt, m]
                shared = joint_evidence.events(y, clean, raw, z, cross.OTHERS)
                ext = {k: np.mean([obs[v][k] for v in cross.OTHERS], 0)
                       for k in ("correct", "repaired_five_closer", "five")}
                same = np.mean([z[n] == y for n in cross.OTHERS], 0)
                changes = dict(r_correct=r["correct"], r_repaired=r["repaired"], r_worse=r["worse"],
                               r_joint=r["repaired_five"], r_strict=r["repaired_five_closer"], r_five=r["five"],
                               two=shared["repaired_twice"], three=shared["right_and_closer"],
                               own=ext["correct"], own_strict=ext["repaired_five_closer"], same=same,
                               own_five=ext["five"], rmse=z["rmse"], ssim=z["ssim"], rms=z["displacement"])
                choices[m] = changes
                original = full["clean", m]["res"]
                overview.append(dict(**tag, method=m, n=len(y), clean=int((original == y).sum()),
                    clean_lost=int(((original != y) & (clean["res"] == y)).sum()),
                    semantic=int((heads[rt, m] == y).sum()), r_damaged=int(r["damaged"].sum()),
                    two_damaged=int(shared["two_damage"].sum()),
                    **{k: int(v.sum()) if v.dtype == bool else round(float(v.mean())*(1 if k in
                       ("rmse", "rms", "ssim") else 100), 7) for k, v in changes.items()}))
            comparisons.append((tag, choices))
    tables.write(DEST/"overview.csv", overview)
    tables.write(DEST/"individual.csv", individual)
    metrics = list(comparisons[0][1][METHODS[0]])
    count = paired(DEST, comparisons, y, metrics, set(metrics)-{"rmse", "rms", "ssim"})
    files = {k: s.sha(DEST/(k+".csv")) for k in ("overview", "individual", "paired")}
    s.paths.write_once(DEST/"verified.json", dict(analysis=s.sha(__file__), plan=s.json_hash(plan), n=len(y),
                       paired=count, records=files, half=s.sha(run.HALF/"benchmark/complete.json"),
                       full=s.sha(s.DOC/"cross_reader/amplitude/verified.json")))
    print("verified strength contrasts", len(overview), len(individual), count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("val", "test"))
    args = p.parse_args()
    development() if args.step == "val" else summarize()
