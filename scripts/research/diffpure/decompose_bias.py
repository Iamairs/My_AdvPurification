"""Paired explanation only. No privileged inputs enter eval_bias. CPU replay."""

import argparse, json, csv
import torch
import torch.nn.functional as F
from advpur.common.config import ROOT
from advpur.common.models.classifier import load_classifier
from eval_bias import load_models
from advpur.research.diffpure.bias import box


def saved(root, tag, start, kind):
    if tag == "pilot":
        data = torch.load(
            root / f"{start:03}_{kind}.pt", map_location="cpu", weights_only=True
        )
        return data["ids"], data["frames"][0], data["frames"][-1]
    data = torch.load(
        root / "spatial" / tag / f"{kind}_{start:03}.pt",
        map_location="cpu",
        weights_only=True,
    )
    return data["ids"], data["x"], data["z"]


def norm(x):
    return x.flatten(1).square().mean(1).sqrt() * 255


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    dev = torch.device("cpu")
    torch.set_num_threads(4)
    models = load_models(root, dev, include_mixed=args.mixed)
    clf, ci = load_classifier(
        c["paths"]["base_classifier"], dev, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    clf.eval()
    rows = []
    for i in range(0, 100, 10):
        ids, x, a = saved(root, args.tag, i, "clean")
        y = torch.tensor([meta["classes"].index(k.split("/")[1]) for k in ids])

        def correct(img):
            return clf(img).argmax(1).eq(y).int()

        for source in ["pgd"] if args.tag == "pilot" else ["pgd", "autoattack"]:
            other, v, b = saved(root, args.tag, i, source)
            assert ids == other
            for mode, model in models.items():
                u, w = model(x), model(v)
                gap = b - a
                field = box(v - x, 9)
                # b - 2w = b - 2u - 2(w-u); attribution depends on the clean partner.
                stat = dict(
                    base=correct(b),
                    base_clipped=correct(b.clamp(0, 1)),
                    field=norm(field),
                    clean=norm(u),
                    adv=norm(w),
                    error=norm(field - w),
                    cos=cosine(w, field),
                    response_cos=cosine(w - u, field),
                    gap=norm(gap),
                    gap_if_adjusted=norm(gap - 2 * (w - u)),
                    gap_smooth=norm(box(gap, 9)),
                    gap_smooth_adjusted=norm(box(gap - 2 * (w - u), 9)),
                    clean_only=correct((b - 2 * u).clamp(0, 1)),
                    response_only=correct((b - 2 * (w - u)).clamp(0, 1)),
                    full=correct((b - 2 * w).clamp(0, 1)),
                    clean_full=correct((a - 2 * u).clamp(0, 1)),
                )
                if args.tag == "pilot":
                    for k in [0.5, 1, 2, 4]:
                        stat[f"pilot_adv_{k}"] = correct(b - k * w)
                        stat[f"pilot_clean_{k}"] = correct(a - k * u)
                for j, key in enumerate(ids):
                    rows.append(
                        dict(
                            sample=key,
                            source=source,
                            model=mode,
                            **{n: t[j].item() for n, t in stat.items()},
                        )
                    )
    with (
        root
        / "spatial"
        / f"{args.tag}{'_mixed' if args.mixed else ''}_decomposition.csv"
    ).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
