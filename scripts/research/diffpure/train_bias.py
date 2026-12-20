"""Exploratory blind estimation of correlated display-domain shifts on clean MSTAR."""

import argparse, json, time
import torch
from advpur.research.diffpure.bias import Bias, box, synthetic
from advpur.common.config import ROOT
from advpur.common.data import make_dataset, PairedDataset
from advpur.common.artifacts import file_hash


def train(root, mode, pairs, mixed=False):
    seed = 20261220
    torch.manual_seed(seed)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    data = make_dataset(c, "train")
    assert len(data) == 2334
    assert data.manifest_sha256 == c["resources"]["manifest_sha256"]
    pair_hash = None
    if pairs:
        paired = PairedDataset(data, ROOT / pairs)
        pair_hash = file_hash(ROOT / pairs / "manifest.json")
        assert paired.manifest["recipe"]["attack"]["steps"] == 10
        images, adv = [torch.stack(t).cuda() for t in list(zip(*paired))[:2]]
        assert (adv - images).abs().max() <= 8 / 255 + 2e-6
    else:
        images = torch.stack([a[0] for a in data]).cuda()
    model = Bias(mode == "detail").cuda()
    comparator = Bias(False).cuda() if mixed else None
    if mixed:
        comparator.load_state_dict(model.state_dict())
    params = (
        [*model.parameters(), *comparator.parameters()] if mixed else model.parameters()
    )
    opt = torch.optim.AdamW(params, lr=0.002)
    total = 2000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=0.0002)
    out = (
        root
        / "spatial"
        / ("mix_training" if mixed else ("paired_" if pairs else "") + mode)
    )
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    start = time.perf_counter()
    history = []
    for i in range(total):
        idx = torch.randint(len(images), (24,), device="cuda")
        x = images[idx]
        if pairs:
            y = adv[idx]
            y[::5] = x[::5]
        else:
            y = synthetic(x, i)
        if mixed:
            # Independent synthetic examples and cached pairs share each batch.
            simulation = synthetic(x, i)
            y[12:] = simulation[12:]
        target = box(y - x, 9)
        prediction = model(y)
        if mixed:
            clean_prediction = model(x)
            matched = (((prediction - clean_prediction - target) * 255) ** 2).mean()
            anchor = ((clean_prediction * 255) ** 2).mean()
            direct = (((comparator(y) - target) * 255) ** 2).mean()
            loss = matched + anchor + direct
        else:
            loss = (((prediction - target) * 255) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (i + 1) % 200 == 0:
            history.append([i + 1, loss.item(), round(time.perf_counter() - start, 1)])
            print(mode, history[-1], flush=True)
    if mixed:
        for name, network in [("mixed_mean", comparator), ("anchor_mean", model)]:
            folder = root / "spatial" / name
            folder.mkdir(exist_ok=False)
            torch.save(network.state_dict(), folder / "bias.pt")
            metadata = dict(
                mode=name,
                pair_hash=pair_hash,
                seed=seed,
                n=len(data),
                train=data.content_sha256,
                history=history,
                sha256=file_hash(folder / "bias.pt"),
            )
            (folder / "train.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf8"
            )
        return
    torch.save(model.state_dict(), out / "bias.pt")
    (out / "train.json").write_text(
        json.dumps(
            dict(
                mode=mode,
                pair_hash=pair_hash,
                seed=seed,
                n=len(data),
                train=data.content_sha256,
                history=history,
                sha256=file_hash(out / "bias.pt"),
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("mode", choices=["mean", "detail"])
    p.add_argument("--pairs")
    p.add_argument(
        "--mixed",
        action="store_true",
        help="Train a matched pair with and without explicit clean identity loss.",
    )
    args = p.parse_args()
    if args.mixed and (not args.pairs or args.mode != "mean"):
        p.error("--mixed requires --pairs and the mean model.")
    torch.set_num_threads(3)
    train(ROOT / args.trace, args.mode, args.pairs, args.mixed)
