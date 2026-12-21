"""Save matched single-view DDIM features for a held-out residual probe."""

import argparse
import json
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from train_detail_geometry import balanced_indices

PICKS = (1, 5, 10, 15, 19)


def observe(pur, image, random_field):
    """Run native sampler once. Store only information available on that route."""
    process = pur.process
    t = torch.full((len(image),), 179, device=image.device, dtype=torch.long)
    state = process.q_sample(2 * image - 1, t, noise=random_field)
    frames = []
    ticks = []
    native = process.p_mean_variance

    def tap(*args, **kwargs):
        result = native(*args, **kwargs)
        ticks.append(args[2][0])
        if len(ticks) in PICKS:
            frames.append(F.avg_pool2d((1 + result["pred_xstart"]) / 2, 4))
        return result

    with patch.object(process, "p_mean_variance", tap):
        z = ((1 + pur._reverse(state)) / 2).clamp(0, 1)
    assert len(ticks) == 20 and len(frames) == len(PICKS)
    return (
        dict(x=image.cpu(), z=z.cpu(), frames=torch.cat(frames, 1).cpu()),
        torch.stack(ticks).tolist(),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--with-val", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    torch.set_num_threads(3)
    dev = torch.device("cuda")
    train, test = [make_dataset(cfg, k) for k in ("train", "test")]
    pair_dir = ROOT / args.pairs
    paired = PairedDataset(train, pair_dir)
    pair_hash = file_hash(pair_dir / "manifest.json")
    anchor = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    assert pair_hash == anchor["pair_hash"] and train.content_sha256 == anchor["train"]
    _, ci = load_classifier(
        cfg["paths"]["base_classifier"], dev, expected_classes=test.classes
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    cache = MstarStandardAttackInputs(
        cfg["evaluation"]["standard_mstar_attack_run"], test, cfg["attacks"], ci
    )
    model, process, info = load_diffusion(cfg, dev)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(
        cfg["purification"],
        sampler="ddim",
        noise_steps=180,
        sampling_steps=20,
        ddim_eta=0.0,
    )
    pur = DiffusionPurifier(model, process, cfg["diffusion"]["model"], sampling).eval()
    out = root / "spatial/trajectory_information"
    out.mkdir(exist_ok=True)
    protocol = dict(
        checkpoint=info["sha256"],
        classifier=ci["sha256"],
        pairs=pair_hash,
        cache=cache.provenance,
        sampling=sampling,
        picks=PICKS,
        batch=10,
    )
    start = time.monotonic()
    taken = set()
    cohorts = [("train", train, 32, 771), ("test", test, 20, 772)]
    if args.with_val:
        cohorts.append(("val", make_dataset(cfg, "val"), 10, 773))
    for split, ds, per_class, seed in cohorts:
        if split == "val":
            paired = PairedDataset(ds, pair_dir)
        indices = balanced_indices(ds, per_class, seed)
        ids = [ds.records[i]["output"] for i in indices]
        assert not taken.intersection(ids) and len(set(ids)) == len(ids)
        taken.update(ids)
        protocol[split] = dict(ids=ids, seed=seed, content=ds.content_sha256)
        rng = torch.Generator(device=dev).manual_seed(seed)
        for j in range(0, len(ids), 10):
            ix = indices[j : j + 10]
            images, labels, keys = zip(*(ds[i] for i in ix))
            x = torch.stack(images).to(dev)
            y = torch.tensor(labels, device=dev)
            assert list(keys) == ids[j : j + 10]
            noise = torch.randn(x.shape, device=dev, generator=rng)
            path = out / f"{split}_{j:03d}.pt"
            if path.exists():
                saved = torch.load(path, weights_only=True)
                assert saved["ids"] == keys and saved["config"] == {
                    k: v for k, v in protocol.items() if k != "ticks"
                }
                protocol["ticks"] = saved["ticks"]
                continue
            views = {"clean": x}
            if split != "test":
                clean, adv, _, names = zip(*(paired[i] for i in ix))
                assert keys == names and torch.equal(torch.stack(clean), x.cpu())
                views["pgd10"] = torch.stack(adv).to(dev)
            else:
                views.update(
                    {
                        a["algorithm"]: cache.batch(a["name"], x, y, keys)
                        for a in cfg["attacks"]
                    }
                )
                assert set(views) == {"clean", "pgd", "autoattack"}
            batch = {}
            for name, view in views.items():
                assert (x - view).abs().max() <= 8 / 255 + 2e-6
                batch[name], ticks = observe(pur, view, noise)
                assert protocol.setdefault("ticks", ticks) == ticks
                if j == 0:
                    t = torch.full((len(x),), 179, device=dev, dtype=torch.long)
                    check = pur._reverse(process.q_sample(2 * view - 1, t, noise=noise))
                    torch.testing.assert_close(
                        ((check + 1) / 2).clamp(0, 1).cpu(),
                        batch[name]["z"],
                        rtol=0,
                        atol=0,
                    )
            torch.save(
                dict(
                    views=batch,
                    noise=F.avg_pool2d(noise, 4).cpu(),
                    labels=y.cpu(),
                    ids=keys,
                    ticks=ticks,
                    config={k: v for k, v in protocol.items() if k != "ticks"},
                ),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
            print(split, j + len(ix), round(time.monotonic() - start, 1), flush=True)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
