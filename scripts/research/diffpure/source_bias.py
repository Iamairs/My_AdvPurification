"""Offline paired feature substitution and source shift diagnostic, validation only."""

import argparse, csv, json
import torch
import torch.nn.functional as F
from advpur.common.config import ROOT
from advpur.common.data import make_dataset, PairedDataset
from advpur.common.attacks.pgd import pgd_eot
from advpur.common.models.classifier import load_classifier
from eval_bias import load_models
from advpur.research.diffpure.bias import box


def cos(x, y):
    return F.cosine_similarity(x.flatten(1), y.flatten(1))


def rms(x):
    return x.square().flatten(1).mean(1).sqrt() * 255


def swap(model, clean, adv):
    # Only for diagnosis. Overwrite the three dispersion/gradient maps with clean ones.
    stored = []
    hook = model.net.register_forward_pre_hook(lambda m, args: stored.append(args[0]))
    try:
        model(clean)
    finally:
        hook.remove()
    hook = model.net.register_forward_pre_hook(
        lambda m, args: (torch.cat([args[0][:, :1], stored[0][:, 1:]], 1),)
    )
    try:
        return model(adv)
    finally:
        hook.remove()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--old", required=True)
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    dev = torch.device("cuda")
    torch.set_num_threads(3)
    models = load_models(root, dev)
    data = make_dataset(c, "val")
    paired = PairedDataset(data, ROOT / args.pairs)
    attack = paired.manifest["recipe"]["attack"]
    old, oi = load_classifier(args.old, dev, expected_classes=data.classes)
    new, ni = load_classifier(
        c["paths"]["base_classifier"], dev, expected_classes=data.classes
    )
    assert oi["sha256"] == paired.manifest["recipe"]["attack_classifier"]["sha256"]
    assert ni["sha256"] == meta["cache"]["classifier_sha256"]
    old.eval()
    new.eval()
    rows = []
    for i in range(0, len(data), 16):
        imgs, v, labels, ids = zip(
            *(paired[j] for j in range(i, min(i + 16, len(data))))
        )
        x = torch.stack(imgs).to(dev)
        y = torch.tensor(labels, device=dev)
        inputs = {"old_cached": torch.stack(v).to(dev)}
        for name, clf in [("old", old), ("new", new)]:
            torch.manual_seed(meta["seed"] + i)
            inputs[name] = pgd_eot(clf, x, y, attack)
        for key, adv in inputs.items():
            target = box(adv - x, 9)
            metrics = {
                "target_rms": rms(target),
                "new_correct": new(adv).argmax(1) == y,
                "old_correct": old(adv).argmax(1) == y,
            }
            pool = lambda img: F.avg_pool2d(img, 4)

            def dispersion(img):
                return (pool(img.square()) - pool(img).square()).clamp_min(1e-8).sqrt()

            change = dispersion(adv) - dispersion(x)
            metrics["std_change"] = rms(change)
            metrics["std_vs_bias"] = cos(change, pool(adv - x))
            metrics["std_vs_smooth"] = cos(change, pool(target))
            metrics["gray_vs_delta"] = cos(
                adv - pool(adv).repeat_interleave(4, 2).repeat_interleave(4, 3), adv - x
            )
            for name, model in models.items():
                estimate = model(adv)
                metrics[name + "_cos"] = cos(estimate, target)
                metrics[name + "_error"] = rms(estimate - target)
                metrics[name + "_clean"] = rms(model(x))
                if name.endswith("detail"):
                    oracle = swap(model, x, adv)
                    metrics[name + "_swap_cos"] = cos(oracle, target)
                    metrics[name + "_swap_error"] = rms(oracle - target)
            for j, k in enumerate(ids):
                rows.append(
                    dict(
                        sample=k,
                        source=key,
                        **{a: b[j].item() for a, b in metrics.items()},
                    )
                )
    with (root / "spatial" / "source.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
