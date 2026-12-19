"""Audit saved logits, compare paired paths and show representative failures."""

import csv, json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def analyze(root):
    torch.set_num_threads(2)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    classes = meta["classes"]
    with (root / "per_pair.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    with (root / "trace.csv").open(encoding="utf8") as f:
        preds = {
            (r["sample"], r["input"], int(r["step"])): int(r["pred"])
            for r in csv.DictReader(f)
        }

    def group(r):
        if r["pgd_final"] == r["class"]:
            return "recovered"
        n = int(r["longest_correct_run"])
        return "never" if n == 0 else ("short" if n < 10 else "sustained")

    groups = [group(r) for r in pairs]
    selected = []
    for g in ["recovered", "sustained", "short", "never"]:
        choices = [j for j, v in enumerate(groups) if v == g]
        if choices:
            choices.sort(key=lambda j: int(pairs[j]["longest_correct_run"]))
            selected.append(choices[len(choices) // 2])
    ticks = [0, 1, 40, 80, 100, 110, 120, 121]
    fig, axes = plt.subplots(
        len(selected),
        len(ticks),
        figsize=(13, len(selected) * 2.1),
        squeeze=False,
        layout="constrained",
    )
    vals = []
    for first in range(0, 100, 10):
        items = []
        for name in ["clean", "pgd"]:
            z = torch.load(
                root / f"{first:03}_{name}.pt", map_location="cpu", weights_only=True
            )
            assert list(z["ids"]) == meta["samples"][first : first + 10]
            assert z["logits"].argmax(-1).T.tolist() == [
                [preds[k, name, s] for s in range(122)] for k in z["ids"]
            ]
            items.append(z)
        u, v = items
        err = (u["frames"] - v["frames"]).square().mean((2, 3, 4))
        sim = F.cosine_similarity(u["features"], v["features"], dim=-1)
        vals.append(torch.stack([err, sim], dim=-1))
        for row, j in enumerate(selected):
            if not first <= j < first + 10:
                continue
            rec = pairs[j]
            for ax, s in zip(axes[row], ticks):
                ax.imshow(
                    v["frames"][s, j - first, 0].clamp(0, 1),
                    vmin=0,
                    vmax=1,
                    cmap="gray",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                pred = classes[preds[rec["sample"], "pgd", s]]
                ax.set_xlabel(
                    pred,
                    color="#14705e" if rec["class"] == pred else "#bd4328",
                    weight="bold",
                )
                if not row:
                    ax.set_title({0: "PGD input", 121: "Output"}.get(s, f"Step {s}"))
            axes[row, 0].set_ylabel(
                rec["class"] + " / " + groups[j] + "\n" + Path(rec["sample"]).stem,
                rotation=0,
                ha="right",
                va="center",
            )
    fig.savefig(root / "examples.png", dpi=140)
    values = torch.cat(vals, dim=1)
    with (root / "paired_distances.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "count", "step", "mse_clean_vs_pgd", "feature_cosine"])
        for g in ["all", "recovered", "sustained", "short", "never"]:
            ix = [j for j, v in enumerate(groups) if g == "all" or v == g]
            if not ix:
                continue
            for s, x in enumerate(values[:, ix].mean(1).tolist()):
                w.writerow([g, len(ix), s, *x])
                if s in [0, 1, 100, 121]:
                    print(g, len(ix), s, *[round(q, 7) for q in x])


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
