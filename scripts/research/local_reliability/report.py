"""核验原片和版本，类内配对重采样。每个原片内先平均攻击和读者。"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import gzip
import io
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.research.local_reliability import protocol as p
from scripts.research.divide_conquer.mstar_report import bootstrap, group_name, load_record

BASES = ("raw", "u100", "u120", "dc200", "top15", "u200")
METRICS = ("accuracy", "others", "ssim", "rmse", "bright_iou", "edge_cos")
QUALITY = ("ssim", "rmse", "bright_iou", "edge_cos")
READERS = p.ev.READERS


class Table:
    def __init__(self, split):
        self.split = split
        self.opts, self.plans = p.settings()
        self.out, self.previous, self.old, self.earlier = p.locations(split)
        self.meta = p.base.read_json(self.out/"protocol.json")
        self.seed = self.meta["seed"]
        self.labels = torch.tensor(self.old["labels"])
        self.groups = list(self.old["inputs"])
        self.methods = list(BASES)+self.opts[split]
        self.dst = p.DOC/"results"/split
        protocol = p.protocol(split, self.old, self.old["arithmetic"], Path(__file__).with_name("run.py"))
        if (self.meta != protocol or self.seed != self.opts["seed"][split] or self.groups[0] != "clean"
                or not (self.labels == torch.arange(10).repeat(len(self.labels)//10)).all()):
            raise ValueError("与登记的输入、权重、推理代码或标签不符")

    def load(self, name, group):
        if name in BASES:
            rec = load_record(self.previous, self.old, self.earlier, name, self.seed, group)
            if name == "raw" and p.dc.digest([rec["output"]]) != self.meta["inputs"][group]:
                raise ValueError("固定输入不匹配")
            return rec
        return p.read(self.out, self.meta, name, self.plans[name], group)

    def summary_protocol(self):
        self.dst.mkdir(exist_ok=True, parents=True)
        atomic_json(self.dst/"protocol.json", dict(
            meta=self.meta, protocol_sha256=json_hash(self.meta), order=list(READERS),
            plans={m: asdict(self.plans[m]) for m in self.opts[self.split]},
            earlier={m: self.earlier["plans"][m] for m in BASES},
            earlier_protocol=self.meta["cohort_sha256"], archives=self.old["archives"],
            bootstrap=dict(strata="class", unit="original_id", n=10000, seed=50033),
            analysis=p.dc.code_hashes(__file__)))


def flat(a):
    return a.double().flatten(1)


def projection(change, perturbation):
    d, v = flat(perturbation), flat(change)
    denominator = d.square().sum(1)
    keep = denominator > 1.e-12
    result = torch.full_like(denominator, float("nan"))
    result[keep] = (d*v).sum(1)[keep]/denominator[keep]
    return result


def scores(table, rec, raw, rawclean, clean):
    info = rec["scores"]
    predicted = torch.stack([info[k] for k in READERS])
    correct = predicted.eq(table.labels)
    clean_correct = rawclean["scores"][READERS[0]] == table.labels
    raw_correct = raw["scores"][READERS[0]] == table.labels
    changed = ~raw_correct & clean_correct
    imp = [info[k] < raw["scores"][k] if k == "rmse" else info[k] > raw["scores"][k] for k in QUALITY]
    improvement = torch.stack(imp).all(0)
    delta = raw["output"]-rawclean["output"]
    dy = rec["output"]-clean["output"]
    row = dict(accuracy=correct[0], others=correct[1:].double().mean(0), all_four=correct.all(0),
               fixed=~raw_correct & correct[0], broken=raw_correct & ~correct[0], eligible=changed,
               recovered=changed & correct[0], recovered_rmse=changed & correct[0] & imp[1],
               recovered_all=changed & correct[0] & improvement,
               improved=improvement, preserved_wrong=(~raw_correct) & (~correct[0]) &
               (info[READERS[0]] == raw["scores"][READERS[0]]),
               pair_rmse=flat(dy).square().mean(1).sqrt()*255., projection=projection(dy, delta))
    row.update({k: v for k, v in zip(READERS[1:], correct[1:])})
    row.update({k: info[k] for k in QUALITY+("change", "direction", "risk_mean", "field_rms",
                                             "realized_rms") if k in info})
    return {k: v.numpy().astype(float) for k, v in row.items()}, predicted.numpy()


def combine(chunks):
    return {k: np.stack([c[k] for c in chunks]) for k in chunks[0]}


def collapse(name, group, data, plan):
    counts = ("fixed", "broken", "eligible", "recovered", "recovered_rmse", "recovered_all",
              "improved", "preserved_wrong")
    rows, n_ids = data["accuracy"].shape
    row = dict(variant=name, group=group, n_ids=n_ids, draws=rows, correct=int(data["accuracy"].sum()))
    for key in counts:
        row[key] = int(data[key].sum())
    for key in (*METRICS, *READERS[1:], "all_four", "change", "pair_rmse", "projection",
                "direction", "risk_mean", "field_rms", "realized_rms"):
        if key not in data or (group == "clean" and key in ("pair_rmse", "projection")):
            row[key] = ""
        elif key in ("field_rms", "realized_rms") and plan and plan.stage == "probe":
            row[key] = ""
        elif key == "direction" and plan and plan.stage == "plain":
            row[key] = ""
        elif key == "projection":
            row[key] = np.nanmean(data[key], axis=1).mean()
        else:
            row[key] = data[key].mean()
    row["nonzero_inputs"] = np.isfinite(data["projection"]).sum()
    return row


def paired(left, right, weights):
    diff = np.stack([(left[k]-right[k]).mean(0) for k in METRICS], axis=1)
    bounds = np.quantile(weights@diff, [.025, .975], axis=0)
    a, b = left["accuracy"], right["accuracy"]
    row = dict(wins=int((a > b).sum()), losses=int((a < b).sum()))
    for i, k in enumerate(METRICS):
        row.update({k: diff[:, i].mean(), k+"_lo": bounds[0, i], k+"_hi": bounds[1, i]})
    return row


def save(path, rows):
    p.base.save_csv(path, [{k: round(float(v), 8) if isinstance(v, (np.floating, float)) else v
                            for k, v in row.items()} for row in rows])


def summarize(table, *, selected=None):
    raw = {key: table.load("raw", key) for key in table.groups}
    by_group = {}
    summaries, cases = [], []
    names = table.methods if selected is None else list(BASES)+selected
    for name in names:
        parts = []
        clean = table.load(name, "clean")
        for key in table.groups:
            item = clean if key == "clean" else table.load(name, key)
            data, pred = scores(table, item, raw[key], raw["clean"], clean)
            parts.append(data)
            for j, label in enumerate(table.labels.tolist()):
                cases.append(dict(method=name, group=group_name(key), index=j, label=label,
                    predictions="|".join(map(str, pred[:, j].tolist())),
                    **{k: round(float(data[k][j]), 7) if np.isfinite(data[k][j]) else ""
                       for k in QUALITY+("projection", "pair_rmse")}))
        for label, group in [(group_name(k), [d]) for k, d in zip(table.groups, parts)]+[("attack_mean", parts[1:])]:
            values = combine(group)
            by_group[name, label] = values
            row = collapse(name, label, values, table.plans.get(name))
            summaries.append(row)
            if label in ("clean", "attack_mean"):
                print(name, label, *(round(float(row[k]), 4) for k in METRICS), "correct", row["correct"])
    if selected is not None:
        return summaries, by_group
    comparisons = [("local", other) for other in names if other != "local"]
    comparisons.extend([("projected", "single"), ("projected", "direct20"), ("projected", "terminal"),
                        ("simple", "double_probe"), ("local_only", "direct20"), ("single", "direct20"),
                        ("sibling", "sibling_plain"), ("clean_only", "clean_plain"), ("rms", "projected"),
                        ("local_single", "single"), ("double_probe", "raw"), ("half", "uniform_half")])
    weights = bootstrap(table.labels.numpy())
    intervals = []
    for a, b in comparisons:
        for group in [group_name(k) for k in table.groups]+["attack_mean"]:
            contrast = paired(by_group[a, group], by_group[b, group], weights)
            intervals.append(dict(left=a, right=b, group=group, n_ids=len(table.labels), **contrast))
    table.summary_protocol()
    save(table.dst/"summary.csv", summaries)
    save(table.dst/"paired.csv", intervals)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(cases[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases)
    (table.dst/"per_image.csv.gz").write_bytes(gzip.compress(text.getvalue().encode("utf-8"), mtime=0))
    return summaries, by_group


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    parser.add_argument("--preview", nargs="+", help="仅查看已有结果，禁止写入正式表")
    args = parser.parse_args()
    torch.set_num_threads(2)
    summarize(Table(args.split), selected=args.preview)
