"""从已判读的历史组检查哪些逐图特征能预测更高档位的收益。无需 GPU。"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/local_reliability"
PROBES = DOC/"adaptive/development"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def signals(table, split, group):
    records = [r for r in table if (r["split"], r["group"]) == (split, group)]
    indices = [int(r["index"]) for r in records]
    if indices != list(range(100 if split == "pilot" else 200)):
        raise ValueError("观测顺序或分母不匹配")
    return {k: np.array([float(r[k]) for r in records]) for k in records[0]
            if k not in ("split", "group", "index")}


def auc(score, win):
    if not win.any() or win.all():
        return ""
    diff = score[win, None]-score[~win]
    return ((diff > 0)+.5*(diff == 0)).mean()


def main():
    fields = read(PROBES/"probes.csv")
    rows = read(DOC/"results/strength/per_image.csv")
    cutoff = np.quantile(signals(fields, "pilot", "clean")["stable_12"], .99)
    counts, ranks, selected = [], [], []
    for group, reader in [("clean", 0), ("fgsm", 0), ("autoattack", 0), ("pgd", 0), ("vit_pgd", 3)]:
        x = signals(fields, "test", group)
        quiet = x["stable_12"] <= cutoff
        strong = ~quiet & (x["ratio_12"] < 1.)
        counts.append(dict(group=group, threshold=cutoff, quiet=quiet.sum(), strong=strong.sum(),
                           weak=(~quiet & ~strong).sum()))
        if group not in ("pgd", "vit_pgd"):
            continue
        source = "resnet18" if reader == 0 else "vit_tiny_patch16"
        methods = {}
        for name in ("wide_positive", "wide120"):
            part = [r for r in rows if (r["source"], r["name"]) == (source, name)]
            if [(int(r["index"]), int(r["label"])) for r in part] != [(i, i % 10) for i in range(200)]:
                raise ValueError("历史预测顺序不匹配")
            methods[name] = np.array([r["predictions"].split("|")[reader] == r["label"] for r in part])
        low, high = methods.values()
        win, loss = ~low & high, low & ~high
        for feature, value in x.items():
            if feature.startswith("oracle_"):
                continue
            ranks.append(dict(source=source, feature=feature, n_benefit=win.sum(), n_harm=loss.sum(),
                              auc_low_wrong=auc(-value, ~low), auc_strong_win=auc(-value, win),
                              corr_true_alignment=np.corrcoef(value, x["oracle_cos_1"])[0, 1]))
        # 只在已看过的 PGD 组复用 20 与 120 档引导。留出组另测干净判定。
        for rule, mask in (("inner_product", strong), ("reverse_ratio", ~quiet & ~strong)):
            selected.append(dict(source=source, rule=rule, strong=mask.sum(), low=low.sum(), high=high.sum(),
                                 chosen=np.where(mask, high, low).sum(), captured=(mask & win).sum(),
                                 cost=(mask & loss).sum(),
                                 random_expectation=low.sum()+(high.sum()-low.sum())*mask.mean()))
    for name, results in (("counts", counts), ("ranks", ranks), ("allocation", selected)):
        save(PROBES/(name+".csv"), results)
    print(*selected, sep="\n")


if __name__ == "__main__":
    main()
