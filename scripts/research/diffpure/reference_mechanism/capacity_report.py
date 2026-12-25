"""Report equal-budget, paired denoising fits, keeping training seeds separate from image draws."""
import argparse
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from common import DOC, json_hash, read, read_csv, sha, write_rows
import capacity_score as evaluation
from paired_readouts import draws

ct = evaluation.ct
SPLITS = {"val": ("clean", "pgd"), "test": ("clean", "pgd", "aa")}
MEASURES = ("pct", "direct_pct", "rmse", "drift", "paired")
CONTRASTS = (
    ("varied", 180, "fixed", 180), ("varied", 100, "fixed", 100),
    ("fixed", 100, "fixed", 180), ("varied", 100, "varied", 180),
)


def verify_run(info, seed):
    prefix = f"capacity_{seed}_"
    config = read(DOC/(prefix+"eval.json"))
    manifest = {row["mode"]: row for row in read_csv(DOC/(prefix+"models.csv"))}
    if (config["parent"] != json_hash(info) or config["script"] != sha(evaluation.__file__)
            or config["models"] != json_hash(manifest) or config["seed"] != seed
            or set(manifest) != set(ct.MODES)):
        raise ValueError(f"Different evaluation protocol for seed {seed}")
    for k in ("initial", "order", "first_noise", "final_noise_state"):
        if manifest["fixed"][k] != manifest["varied"][k]:
            raise ValueError(f"Mismatched {k} at seed {seed}")
    if manifest["fixed"]["ema"] == manifest["varied"]["ema"]:
        raise ValueError("Both runs have identical EMA parameters")
    trace = read_csv(DOC/(prefix+"trace.csv"))
    for mode in ct.MODES:
        steps = [int(r["step"]) for r in trace if r["mode"] == mode and int(r["seed"]) == seed]
        if steps != list(range(250, ct.STEPS+1, 250)) or int(manifest[mode]["step"]) != steps[-1]:
            raise ValueError("Incomplete paired training")
    return prefix


def evaluate(seeds):
    info = read(DOC/"capacity.json")
    if info["script"] != sha(ct.__file__) or info["seeds"] != list(ct.SEEDS):
        raise ValueError("Registered capacity training has changed")
    raw, hits, labels = defaultdict(list), defaultdict(list), {}
    for seed in seeds:
        prefix = verify_run(info, seed)
        blocks = defaultdict(list)
        for r in read_csv(DOC/(prefix+"items.csv")):
            if int(r["seed"]) != seed or r["condition"] != "180":
                raise ValueError("Inconsistent test condition")
            blocks[r["split"], r["route"], r["mode"], int(r["actual"])].append(r)
        if len(blocks) != 20:
            raise ValueError("Missing or repeated experimental groups")
        for score in read_csv(DOC/(prefix+"scores.csv")):
            split, route, mode, q = score["split"], score["route"], score["mode"], int(score["actual"])
            layer = score["layers"]
            group = blocks[split, route, mode, q]
            ordered = [(r["sample"], int(r["label"])) for r in group]
            expected = 413 if split == "val" else 2425
            if (len({sid for sid, _ in ordered}) != expected or len(ordered) != expected
                    or labels.setdefault(split, ordered) != ordered or int(score["n"]) != expected):
                raise ValueError("Paired readout IDs or labels differ")
            ok = np.array([r["layer_"+layer] == r["label"] for r in group])
            direct = sum(r["direct"] == r["label"] for r in group)
            if int(score["correct"]) != ok.sum() or direct != int(score["direct"]):
                raise ValueError("Inconsistent accuracy in paired fit")
            key = split, route, layer, mode, q
            raw[key].append(dict(pct=100*float(ok.mean()), direct_pct=100*direct/expected,
                                 **{k: float(score[k]) for k in MEASURES[2:]}))
            hits[key].append(ok)
    return raw, hits, labels


def describe(raw, hits, labels, count):
    scores, paired = [], []
    for split, routes in SPLITS.items():
        y = [label for _, label in labels[split]]
        ix = draws(y, n=5000)
        for route in routes:
            for layer in evaluation.LAYERS:
                tag = dict(split=split, route=route, layers=layer, seeds=count, n=len(y))
                correct = {}
                for mode in ct.MODES:
                    for q in evaluation.LEVELS:
                        key = split, route, layer, mode, q
                        if len(hits[key]) != count:
                            raise ValueError(f"Incomplete seeds for {key}")
                        correct[mode, q] = np.array(hits[key], dtype=np.float64)
                        row = dict(**tag, mode=mode, actual=q, condition=180)
                        for k in MEASURES:
                            values = [r[k] for r in raw[key]]
                            row[k] = round(mean(values), 7)
                            row[k+"_sd"] = round(stdev(values), 7) if count > 1 else None
                        scores.append(row)
                for mode, q, ref, p in CONTRASTS:
                    d = 100*(correct[mode, q]-correct[ref, p])
                    # One value per image. Do not treat repeated seeds as independent scenes.
                    effects = d.mean(1).tolist()
                    low, high = np.quantile(d.mean(0)[ix].mean(1), [.025, .975])
                    paired.append(dict(**tag, mode=mode, actual=q, baseline=ref, base_actual=p,
                                       net_pp=round(mean(effects), 5),
                                       sd=round(stdev(effects), 5) if count > 1 else None,
                                       lo=round(float(low), 5), hi=round(float(high), 5),
                                       positive_seeds=sum(x > 0 for x in effects),
                                       **{f"diff_{s}": round(v, 5) for s, v in zip(ct.SEEDS, effects)}))
    return scores, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=int, choices=(1, 2), help="Inspect finished pairs without writing tables")
    args = parser.parse_args()
    seeds = ct.SEEDS[:args.preview] if args.preview else ct.SEEDS
    scores, paired = describe(*evaluate(seeds), len(seeds))
    for row in scores:
        if row["split"] == "test" and row["layers"] == "123":
            print(row["route"], row["mode"], row["actual"], row["pct"], row["pct_sd"])
    if not args.preview:
        write_rows(DOC/"capacity_summary.csv", scores)
        write_rows(DOC/"capacity_paired.csv", paired)


if __name__ == "__main__":
    main()
