"""Train matched finite-chip residual heads at fixed pixel and physical wavelength ranges."""

import argparse
import json
from pathlib import Path
import time

import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import PairedDataset, make_dataset, source_manifest
from advpur.research.diffpure.bias import Bias, box, synthetic
from advpur.research.diffpure.bias_bands import radial_dct

from context_scale_audit import spacings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--steps", type=int, default=1000)
    args = p.parse_args()
    if args.steps <= 0:
        p.error("Positive step count required.")
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    data = make_dataset(c, "train")
    pairs = PairedDataset(data, ROOT / args.pairs)
    src = Path(source_manifest(data)["raw_root"])
    anchor = json.loads(
        (root / "spatial/anchor_mean/train.json").read_text(encoding="utf8")
    )
    pair_hash = file_hash(ROOT / args.pairs / "manifest.json")
    assert anchor["train"] == data.content_sha256 and anchor["pair_hash"] == pair_hash
    assert len(data) == 2334 and len(data) == len(pairs)
    seed = 20261226
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    images = torch.empty((len(data), 1, 128, 128))
    old = torch.empty_like(images)
    mm = []
    for i, record in enumerate(data.records):
        images[i], old[i], _, sid = pairs[i]
        assert record["output"] == sid
        mm.append(spacings(record, src))
    assert (images - old).abs().max() <= 8 / 255 + 2e-6
    spacing = torch.tensor(mm, device=device).float() / 1000
    models = torch.nn.ModuleDict(dict(pixel=Bias(False), physical=Bias(False))).to(
        device
    )
    models["physical"].load_state_dict(models["pixel"].state_dict())
    opt = torch.optim.AdamW(models.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0002)
    out = root / "spatial" / f"long_band_anchor_{args.steps}"
    out.mkdir(exist_ok=False)
    log = out / "log.jsonl"
    settings = dict(
        seed=seed,
        steps=args.steps,
        batch=24,
        train=data.content_sha256,
        pair_hash=pair_hash,
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        bands=dict(pixel=32, physical_m=8),
        cap=8 / 255,
        exclude_dc=True,
        target="projected signed input residual with zero identity anchor",
    )
    (out / "protocol.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    rows = []
    for i in range(args.steps):
        ix = torch.randint(len(data), (24,), generator=rng)
        clean = images[ix].to(device)
        obs = old[ix].to(device)
        sim = synthetic(clean, i)
        obs[12:] = sim[12:]
        target = box(obs - clean, 9)
        metrics = []
        for k, model in models.items():
            edge = 1 / 32 if k == "pixel" else spacing[ix.to(device)] / 8
            raw, foo = model(torch.cat((obs, clean))).chunk(2)
            w = radial_dct(raw - foo, high=edge)
            ground = radial_dct(target, high=edge)
            match = (255 * (w - ground)).square().mean()
            identity = (255 * radial_dct(foo, high=edge)).square().mean()
            metrics.append(torch.stack((match + identity, match, identity)))
        losses = torch.stack(metrics)
        if not torch.isfinite(losses).all():
            raise FloatingPointError(i)
        opt.zero_grad(set_to_none=True)
        losses[:, 0].sum().backward()
        opt.step()
        lr.step()
        rows.append(losses.detach())
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == args.steps:
            row = dict(
                step=i + 1,
                loss=torch.stack(rows).mean(0).tolist(),
                seconds=round(time.perf_counter() - start, 2),
            )
            rows.clear()
            print(row, flush=True)
            with log.open("a", encoding="utf8") as f:
                print(json.dumps(row), file=f)
            torch.save(
                dict(step=i + 1, settings=settings, models=models.state_dict()),
                out / "next.pt",
            )
            (out / "next.pt").replace(out / "last.pt")


if __name__ == "__main__":
    main()
