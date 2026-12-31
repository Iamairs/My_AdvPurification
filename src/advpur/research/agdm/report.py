"""Compact, reproducible paired tables. Resample chip IDs, not attacks, draws or readers."""
from __future__ import annotations

import csv
from functools import lru_cache
import io
import numpy as np
from scipy.stats import binomtest

from ...common.artifacts import atomic_json
from .resources import RECORDS, folder, res

READERS = ("resnet18", "mobilenet_v1", "vgg19", "vit_tiny_patch16")
FIDELITY = ("rmse255", "ssim", "edge_cos", "bright_iou", "semantic_cos", "delta_base255", "delta_input255")
SOURCES = ("clean", "pgd", "fgsm", "autoattack")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No observations for {path}")
    buf = io.StringIO()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    out = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue().encode("utf-8"))


@lru_cache(maxsize=8)
def bootstrap_indices(n):
    if n%10 or n <= 0:
        raise ValueError("Only use balanced, interleaved chip IDs")
    g = np.random.default_rng(85122)
    idx = 10*g.integers(0, n//10, size=(10000, n//10, 10))+np.arange(10)[None, None, :]
    return idx.reshape(10000, n)


def difference(values):
    """Paired percentage points on one value per unique chip, stratified by class."""
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Expected a finite paired vector")
    if a.size and a.min() == a.max():
        return dict(delta_pp=float(a[0])*100, lo95=float(a[0])*100, hi95=float(a[0])*100)
    lo, hi = np.percentile(a[bootstrap_indices(len(a))].mean(1)*100, [2.5, 97.5])
    return dict(delta_pp=a.mean()*100, lo95=lo, hi95=hi)


def paired(y, pred, anchor, ref):
    good, base, right = pred == y, anchor == y, ref == y
    rescue, damage = ~base & good, base & ~good
    gain, loss = int(rescue.sum()), int(damage.sum())
    return dict(n=len(y), corrected=gain, damaged=loss,
                flipped=int((pred != anchor).sum()), wrong_ref=int((~right).sum()),
                wrong_ref_at_risk=int((~right & base).sum()), damaged_wrong=int((damage & ~right).sum()),
                followed_wrong=int((damage & (pred == ref)).sum()),
                corrected_wrong=int((rescue & ~right).sum()), corrected_right=int((rescue & right).sum()),
                damaged_right=int((damage & right).sum()), agreement=int((pred == ref).sum()),
                exact_p=binomtest(gain, gain+loss).pvalue if gain+loss else 1.,
                **difference(good.astype(float)-base))


def columns(obj):
    return {k: np.asarray(v) for k, v in obj["rows"].items()}


def training(cfg):
    root = folder(cfg)
    train = res.read_json(root/"auxiliary/training.json")
    if train["status"] != "complete":
        raise ValueError("Incomplete auxiliary training")
    history = train.pop("history")
    write_csv(RECORDS/"auxiliary_epochs.csv",
              [dict(epoch=p["epoch"], lr=p["lr"], **p["loss"], **p["val"], seconds=p["seconds"])
               for p in history])
    atomic_json(RECORDS/"training.json", train)
    validation = res.read_json(root/"validation.json")
    if "selection" not in validation or validation["identity"]["auxiliary"] != train["best"]:
        raise ValueError("Validation not locked")
    atomic_json(RECORDS/"validation.json", validation)
    for file in root.glob("benchmark_*.json"):
        result = res.read_json(file)
        if set(result["times"]) == {"ddpm", "agdm", "joint", "sar_both"}:
            atomic_json(RECORDS/file.name, result)


def summarize(cfg, *, repeat=0, methods=None, require_complete=True):
    root = folder(cfg)/f"fixed_{repeat}"
    identity = res.read_json(root/"protocol.json")
    y = np.asarray(identity["y"])
    if len(y) != 200 or not np.array_equal(y, np.arange(200)%10):
        raise ValueError("Wrong cohort")
    rules = identity["policies"]
    methods = methods or [*rules, *identity["diffpure"]]
    expected = list(dict.fromkeys(["input", "ddpm", *methods]))
    dest = RECORDS if not repeat else RECORDS/f"repeat_{repeat}"
    atomic_json(dest/"protocol.json", identity)
    chosen = identity["selection"]["control"]
    anchors = ["input", "ddpm", "agdm", "adapted", "multi_late", "matched", "random", chosen,
               "stress_late", "stress_matched", "stress_random"]
    table, transitions, reliability, item_rows, margin_rows = [], [], {}, [], []
    outcomes = {}
    for source in SOURCES:
        group = root/source
        if not (group/"reference.json").exists() and not require_complete:
            continue
        recorded = res.read_json(group/"reference.json")
        refs = columns(recorded)
        reliability[source] = dict(multi=recorded["stats"], single=recorded["single_stats"])
        files = {key: group/(key+".json") for key in expected}
        if require_complete and any(not f.is_file() for f in files.values()):
            raise ValueError(f"Incomplete fixed evaluation: {source}")
        results = {k: columns(res.read_json(path)) for k, path in files.items() if path.is_file()}
        if "ddpm" not in results:
            continue
        outcomes[source] = {}
        for i in range(len(y)):
            item_rows.append(dict(source=source, index=i, y=y[i], **{"ref_"+k: a[i] for k, a in refs.items()},
                                  **{k: scores["resnet18"][i] for k, scores in results.items()}))
        for name, z in results.items():
            if any(len(v) != len(y) or not np.isfinite(v).all() for v in z.values()):
                raise ValueError("Missing per-chip outputs")
            if name in ("ordinary", "adapted_ordinary"):
                ref = results["input"]["resnet18"]
            else:
                ref = refs["multi" if rules.get(name, {}).get("multi") else "single"]
            acc = {key: int((z[key] == y).sum()) for key in (*READERS, "auxiliary")}
            fields = {k: z[k].mean() for k in FIDELITY}
            fields["class_margin"] = z["class_margin"].mean()
            if name not in ("ddpm", "input"):
                change = z["class_margin"]-results["ddpm"]["class_margin"]
                for tag, mask in (("all", np.ones(len(y), dtype=bool)), ("right", ref == y), ("wrong", ref != y)):
                    if mask.any():
                        v = change[mask]
                        margin_rows.append(dict(source=source, method=name, reference=tag, n=int(mask.sum()),
                                                gain=float(v.mean()), median=float(np.median(v)),
                                                mean_abs=float(np.abs(v).mean()), improved=int((v > 0).sum()),
                                                unchanged=int((v == 0).sum()),
                                                delta_base255=float(z["delta_base255"][mask].mean())))
            table.append(dict(source=source, method=name, n=len(y), **acc, **fields,
                              single=int((refs["single"] == y).sum()), multi=int((refs["multi"] == y).sum()),
                              vs_ref_lost=int(((ref == y) & (z["resnet18"] != y)).sum()),
                              vs_ref_won=int(((ref != y) & (z["resnet18"] == y)).sum())))
            outcomes[source][name] = np.stack([z[k] == y for k in READERS]).astype(float)
            for anchor in anchors:
                if name != anchor and anchor in results:
                    transitions.append(dict(source=source, method=name, anchor=anchor,
                                            **paired(y, z["resnet18"], results[anchor]["resnet18"], ref)))
    if not table:
        raise ValueError("No paired rows")
    write_csv(dest/"fixed.csv", table)
    write_csv(dest/"transitions.csv", transitions)
    if margin_rows:
        write_csv(dest/"margins.csv", margin_rows)
    write_csv(dest/"predictions.csv", item_rows)
    atomic_json(dest/"reliability.json", reliability)
    if all(a in outcomes for a in SOURCES[1:]):
        common = [k for k in expected if all(k in outcomes[a] for a in SOURCES[1:])]
        pooled = {k: np.stack([outcomes[a][k] for a in SOURCES[1:]]).mean(0) for k in common}
        compare = []
        for k, matrix in pooled.items():
            for anchor in anchors:
                if anchor not in pooled or k == anchor:
                    continue
                for reader, subset in (("original", slice(0, 1)), ("other_mean", slice(1, 4))):
                    a, b = matrix[subset].mean(0), pooled[anchor][subset].mean(0)
                    compare.append(dict(reader=reader, method=k, anchor=anchor, n_ids=len(y),
                                        accuracy=100*a.mean(), **difference(a-b)))
        if compare:
            write_csv(dest/"pooled.csv", compare)
    return table


def summarize_eot(cfg, run_id):
    root = folder(cfg)/"adaptive"/run_id
    dest = RECORDS/"adaptive"/run_id
    info = res.read_json(root/"protocol.json")
    settings = info["settings"]
    n, batch = len(info["y"]), settings["batch"]
    y = np.array(info["y"])
    if n % batch or not np.array_equal(y, np.arange(n)%10):
        raise ValueError("Unbalanced or partial EOT set")
    atomic_json(dest/"protocol.json", info)
    rows, totals, paired_rates = [], [], {}
    for name in cfg["agdm"]["adaptive"][run_id]["methods"]:
        records = [res.read_json(root/name/f"{i:03d}.json") for i in range(n//batch)]
        if any(r["method"] != name or r["start"] != i*batch or r["n"] != batch
               or len(r["repeats"]) != settings["draws"] for i, r in enumerate(records)):
            raise ValueError("Misaligned adaptive predictions")
        def field(key):
            return np.concatenate([np.asarray(r[key]) for r in records])
        def draws(key):
            return np.concatenate([np.asarray([d[key] for d in r["repeats"]]) for r in records], 1)
        rates = (draws("resnet18") == y[None, :]).mean(0)
        if (not np.allclose(rates, field("hit_rate")) or field("linf").max() > 8/255+2e-6
                or not np.isfinite(field("linf")).all()):
            raise ValueError("Check EOT scoring or threat radius")
        paired_rates[name] = rates
        for index in range(n):
            rows.append(dict(method=name, index=index, y=y[index], fraction_correct=rates[index],
                             mean_logits=field("mean_logits")[index], auxiliary_input=field("auxiliary_input")[index],
                             linf=field("linf")[index]))
        totals.append(dict(method=name, n=n, draws=settings["draws"], **{k: float((draws(k) == y).mean())
                           for k in (*READERS, "auxiliary")}, mean_logits=int((field("mean_logits") == y).sum()),
                           auxiliary_input=int((field("auxiliary_input") == y).sum()),
                           target_input=int((field("input_model") == y).sum()), max_linf=field("linf").max(),
                           **{k: draws(k).mean() for k in FIDELITY if k != "delta_base255"},
                           seconds=sum(r["seconds"] for r in records)))
    write_csv(dest/"predictions.csv", rows)
    write_csv(dest/"summary.csv", totals)
    if len(paired_rates)>1:
        write_csv(dest/"differences.csv", [dict(method=k, anchor=anchor, **difference(v-a))
                                          for k, v in paired_rates.items() for anchor, a in paired_rates.items()
                                          if k != anchor])
    return totals


def repeats(cfg, *, indices, methods):
    """Average over random fields per chip before any chip-level inference."""
    if not indices or indices[0] != 0 or len(set(indices)) < 2 or len(set(indices)) != len(indices):
        raise ValueError("Include the initial field and at least one independent field")
    base = folder(cfg)
    roots = [base/f"fixed_{i}" for i in indices]
    ids = [res.read_json(path/"protocol.json") for path in roots]
    for field in ("test_ids", "y", "readers", "native", "temperature", "selection", "policies"):
        if any(i[field] != ids[0][field] for i in ids):
            raise ValueError(f"Mismatched repeat identity: {field}")
    for field in ("seed", "obs_seed"):
        if len(set(i[field] for i in ids)) != len(ids):
            raise ValueError("Repeated random stream")
    y = np.array(ids[0]["y"])
    all_records, summary, contrasts = [], [], []
    attacks = {}
    for source in SOURCES:
        outcomes = {}
        ref = np.stack([columns(res.read_json(r/source/"reference.json"))["multi"] for r in roots])
        for name in methods:
            all_scores = [columns(res.read_json(r/source/(name+".json"))) for r in roots]
            predictions = np.stack([record["resnet18"] for record in all_scores])
            accuracy = (predictions == y).mean(1)
            outcomes[name] = (predictions == y).astype(float)
            summary.append(dict(source=source, method=name, seeds=len(indices), n=len(y),
                                mean=accuracy.mean(), std=accuracy.std(ddof=1), lo=accuracy.min(), hi=accuracy.max(),
                                changed_between_seeds=int((predictions != predictions[:1]).any(0).sum()),
                                ref_lost=int(((predictions != y) & (ref == y)).sum()),
                                ref_won=int(((predictions == y) & (ref != y)).sum())))
            for i, scores in zip(indices, all_scores, strict=True):
                all_records.append(dict(source=source, field=i, method=name, n=len(y),
                                        **{k: int((scores[k] == y).sum()) for k in READERS}))
        if source != "clean":
            attacks[source] = outcomes
        for name in methods:
            for anchor in ("ddpm", "multi_late", "matched", "random"):
                if name != anchor and anchor in methods:
                    differences = outcomes[name]-outcomes[anchor]
                    contrasts.append(dict(source=source, method=name, anchor=anchor, seeds=len(indices),
                                          n=len(y), wins=int((differences>0).sum()),
                                          losses=int((differences<0).sum()), **difference(differences.mean(0))))
    for name in methods:
        for anchor in ("ddpm", "multi_late", "matched", "random"):
            if name != anchor and anchor in methods:
                diff = np.stack([group[name]-group[anchor] for group in attacks.values()])
                contrasts.append(dict(source="attack_mean", method=name, anchor=anchor, seeds=len(indices),
                                      n=len(y), wins=int((diff>0).sum()), losses=int((diff<0).sum()),
                                      **difference(diff.mean((0, 1)))))
    write_csv(RECORDS/"fields.csv", all_records)
    write_csv(RECORDS/"field_summary.csv", summary)
    write_csv(RECORDS/"field_differences.csv", contrasts)
