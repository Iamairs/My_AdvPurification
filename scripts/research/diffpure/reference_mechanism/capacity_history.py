"""When do the fixed-noise training and clean validation responses start to differ?"""
import argparse
from collections import defaultdict
from statistics import mean

import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, save, sha, valid, write_rows
import capacity_score as evaluation

ct = evaluation.ct
ROOT = ct.OUT/"capacity_ema_series"
DEST = DOC/"capacity_history"
SEEDS = (42026, 42027)
STEPS = tuple(range(5000, ct.STEPS+1, 5000))


def snapshot(mode, seed, step):
    return ROOT/f"{mode}_{seed}_{step}.pt"


def capture(base, seed):
    """Copy the current even checkpoint slot only, leaving the live training run untouched."""
    meta = read(DOC/"capacity.json")
    ROOT.mkdir(exist_ok=True)
    for mode in ct.MODES:
        path = base/f"{mode}_{seed}/slot0.pt"
        if not path.with_suffix(".json").exists():
            continue
        stamp = read(path.with_suffix(".json"))
        step = stamp["identity"][-1]
        if step not in STEPS or stamp["identity"] != ct.checkpoint(meta, mode, seed, step)[1]:
            raise ValueError(f"Different training protocol for {path}")
        destination = snapshot(mode, seed, step)
        key = stamp["identity"]+[stamp["sha256"]]
        if destination.exists():
            if not valid(destination, key):
                raise ValueError("Check existing EMA snapshot before resuming")
            continue
        saved = load(path, stamp["identity"])
        if (saved["step"] != step or saved["trace"][-1]["step"] != step
                or read(path.with_suffix(".json")) != stamp):
            raise ValueError("The live checkpoint changed while reading")
        save(destination, dict(ema=saved["ema"], stamp=saved["stamp"], step=step,
                               noise=saved["noise"], row=saved["trace"][-1]), key)
        if not valid(destination, key):
            raise ValueError("Failed to verify EMA snapshot")
        print(destination.name, stamp["sha256"], flush=True)
    print("available", [p.stem for p in ROOT.glob(f"*_{seed}_*.pt")], flush=True)


def read_snapshot(meta, mode, seed, step):
    path = snapshot(mode, seed, step)
    record = read(path.with_suffix(".json"))
    key = record["identity"]
    if len(key) != 5 or key[:-1] != ct.checkpoint(meta, mode, seed, step)[1]:
        raise ValueError("Unexpected checkpoint metadata")
    state = load(path, key)
    if state["step"] != step or state["row"]["step"] != step or state["row"]["mode"] != mode:
        raise ValueError("Unexpected snapshot")
    return state, record


def measures(features, fitted, head, layer, split, route):
    x = features["stats"][route]
    obs = reg.select(x, layer)
    pred = fitted(obs)
    code = fitted.encode(obs)
    label = features["y"]
    scores = head(pred)
    if not torch.isfinite(scores).all():
        raise ValueError("Invalid feature prediction")
    original = head(evaluation.tr.blocks(x)[3][:, :512])
    row = dict(layers=layer, split=split, route=route, n=len(label),
               correct=int((scores.argmax(1) == label).sum()), direct=int((original.argmax(1) == label).sum()),
               concentration=float(code.mean(0).norm()), variance=float(pred.var(0, unbiased=False).mean()),
               rmse=float(features["error"][route].mean()))
    return row, scores.argmax(1).tolist()


@torch.no_grad()
def evaluate(device, seed):
    if not device:
        raise ValueError("Choose the same logical device as capacity_score")
    spec = begin(device, .12)
    train = fetch(spec, "train", "clean")
    info = read(DOC/"capacity.json")
    if info != ct.protocol(spec, device):
        raise ValueError("Different training protocol")
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    head = paths.classifier(spec, "cpu").backbone.fc
    data = {s: evaluation.cohort(spec, s, device) for s in ("train", "val")}
    if data["train"][0] != train["ids"] or set(data["train"][0]) & set(data["val"][0]):
        raise ValueError("Wrong clean training set")
    if len(data["train"][0]) != 2334 or len(data["val"][0]) != 413:
        raise ValueError("Wrong number of observations")
    DEST.mkdir(exist_ok=True)
    records, items, checks, pairs = [], [], [], {}
    for step in STEPS:
        for mode in ct.MODES:
            kept, record = read_snapshot(info, mode, seed, step)
            stamp = (kept["stamp"], ct.fingerprint([kept["noise"]]))
            if stamp != pairs.setdefault(step, stamp):
                raise ValueError("Different example order or noise at the same step")
            pur.model.load_state_dict(kept["ema"], strict=True)
            checks.append(dict(seed=seed, mode=mode, step=step, checkpoint=record["identity"][-1],
                               ema=ct.fingerprint(pur.model.parameters()), noise_state=stamp[1],
                               snapshot=record["sha256"], loss=kept["row"]["mean_loss"]))
            del kept
            for q in evaluation.LEVELS:
                tag = dict(seed=seed, mode=mode, step=step, actual=q)
                fitted = {}
                for split, pack in data.items():
                    path = ROOT/"features"/f"{mode}_{seed}_{step}_{q}_{split}.pt"
                    identity = [json_hash(record), sha(__file__), sha(evaluation.__file__), split, q,
                                json_hash(spec), sha(evaluation.ablation.__file__)]
                    if not valid(path, identity):
                        def first(x, eps):
                            return evaluation.ablation.estimate(pur.process, pur.noise_model, x, eps, q, 180)
                        state = evaluation.extract(net, pur, "capacity", pack, device, fn=first)
                        save(path, state, identity)
                    g = load(path, identity)
                    if g["ids"] != pack[0] or not torch.equal(g["y"], pack[1]):
                        raise ValueError("Sample identity mismatch")
                    if split == "train":
                        fitted = {l: ro.SemanticReference(reg.select(g["stats"]["clean"], l), train["deep"][:, 0])
                                  for l in evaluation.LAYERS}
                    for route in g["stats"]:
                        preds = {}
                        for layer, model in fitted.items():
                            row, preds["layer_"+layer] = measures(g, model, head, layer, split, route)
                            records.append(dict(**tag, **row))
                        for i, sample in enumerate(g["ids"]):
                            items.append(dict(**tag, split=split, route=route, sample=sample, label=int(g["y"][i]),
                                              **{k: p[i] for k, p in preds.items()}))
                print(seed, step, mode, q, [v["correct"] for v in records[-4:]], flush=True)
    protocol = dict(config=json_hash(info), source=json_hash(spec), steps=list(STEPS), seed=seed,
                    train=json_hash(data["train"][0]), val=json_hash(data["val"][0]), device=device,
                    levels=list(evaluation.LEVELS), script=sha(__file__), model=sha(evaluation.ablation.__file__),
                    kernel=sha(ro.__file__), eval_script=sha(evaluation.__file__), batch=evaluation.BS)
    paths.write_once(DEST/f"{seed}.json", protocol)
    for name, table in (("checkpoints", checks), ("scores", records), ("items", items)):
        write_rows(DEST/f"{seed}_{name}.csv", table)


def summarize():
    table = defaultdict(list)
    for seed in SEEDS:
        if read(DEST/f"{seed}.json")["script"] != sha(__file__):
            raise ValueError("History configuration changed")
        final = {r["mode"]: r for r in read_csv(DOC/f"capacity_{seed}_models.csv")}
        for r in read_csv(DEST/f"{seed}_checkpoints.csv"):
            if int(r["step"]) == ct.STEPS:
                row = final.pop(r["mode"])
                if row["ema"] != r["ema"] or row["sha256"] != r["checkpoint"]:
                    raise ValueError("Different final checkpoint")
        if final:
            raise ValueError("Missing final checkpoint")
        validation = {(r["mode"], r["actual"], r["layers"], r["route"]): r
                      for r in read_csv(DOC/f"capacity_{seed}_scores.csv") if r["split"] == "val"}
        for r in read_csv(DEST/f"{seed}_scores.csv"):
            if r["split"] == "val" and int(r["step"]) == ct.STEPS:
                old = validation.pop((r["mode"], r["actual"], r["layers"], r["route"]))
                if any(old[k] != r[k] for k in ("direct", "correct", "n")):
                    raise ValueError("Previous validation result changed")
            key = tuple(r[k] for k in ("mode", "step", "actual", "layers", "split", "route"))
            table[key].append(r)
        if validation:
            raise ValueError("Missing validation results")
    scores = []
    for group in table.values():
        if len(group) != 2 or {int(r["seed"]) for r in group} != set(SEEDS):
            raise ValueError("Incomplete paired trajectory")
        row = {k: group[0][k] for k in ("mode", "step", "actual", "layers", "split", "route", "n")}
        for k in ("rmse", "concentration", "variance", "correct", "direct"):
            row[k] = mean(float(r[k]) for r in group)
        row["pct"] = round(100*row["correct"]/int(row["n"]), 6)
        scores.append(row)
    if len(scores) != 120:
        raise ValueError("Expected five complete time points")
    write_rows(DEST/"summary.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "evaluate", "summary"))
    p.add_argument("seed", type=int, nargs="?", choices=SEEDS)
    p.add_argument("--device")
    p.add_argument("--root", help="Training checkpoint root, if different from the primary directory")
    args = p.parse_args()
    if args.action == "summary":
        summarize()
    elif args.seed is None:
        p.error("Supply a seed for capture and evaluate")
    elif args.action == "capture":
        from advpur.common.config import resolve_path
        capture(resolve_path(args.root) if args.root else ct.ROOT, args.seed)
    else:
        evaluate(args.device, args.seed)
