"""Evaluate the reverse-step geometry supervision with matched DDIM noise."""

import argparse
import csv
import json
import time

import torch
from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.step_geometry import StepCorrection, refine_reverse

from aspect_bias import descriptors
from eval_bias import load_models, select


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--trained-steps", type=int, default=1000)
    p.add_argument("--offset", type=int, default=154)
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--timing", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    device = torch.device("cuda")
    torch.set_num_threads(3)
    data = make_dataset(config, "test")
    classifier, ci = load_classifier(
        config["paths"]["base_classifier"], device, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    cases = config["attacks"]
    cache = MstarStandardAttackInputs(
        config["evaluation"]["standard_mstar_attack_run"], data, cases, ci
    )
    native, process, info = load_diffusion(config, device)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(
        config["purification"],
        sampler="ddim",
        noise_steps=180,
        sampling_steps=20,
        ddim_eta=0.0,
    )
    pur = DiffusionPurifier(
        native, process, config["diffusion"]["model"], sampling
    ).eval()
    reference = load_models(root, device, include_mixed=True)["anchor_mean"]
    trained = root / "spatial" / f"step_geometry_{args.trained_steps}"
    last_ckpt = trained / "last.pt"
    payload = torch.load(last_ckpt, map_location="cpu", weights_only=True)
    assert (
        payload["step"] == args.trained_steps
        and payload["protocol"]["pretrained"] == info["sha256"]
    )
    head = torch.nn.ModuleDict(
        dict(lowband=StepCorrection(), geometry=StepCorrection())
    )
    head.load_state_dict(payload["heads"])
    head.eval().to(device)
    indices = select(data, meta, args.per_class, args.offset)
    assert len(indices) == len(set(indices))
    timing = None
    if args.timing:
        indices = indices[:30]
        timing = {
            "early": [0.0] * 10 + [1.0] * 10,
            "late": [1.0] * 10 + [0.0] * 10,
            "spread": [0.5] * 20,
        }
    ids = [data.records[i]["output"] for i in indices]
    for tag in (
        "test_0_40",
        "sde_test_40_10",
        "teacher_test_50_40",
        "mixed_test_90_40",
        "mixed_sde_test_130_12",
        "mixed_sde_test_142_12",
    ):
        path = root / "spatial" / tag / "pred.csv"
        if path.exists():
            with path.open(encoding="utf8") as f:
                previous = {r["sample"] for r in csv.DictReader(f)}
            assert not previous.intersection(ids)
    seed = meta["seed"]
    gen = torch.Generator(device=device).manual_seed(seed)
    out = root / "spatial" / f"step_geometry_test_{args.offset}_{args.per_class}"
    if timing:
        out = out.with_name(out.name + "_timing")
    out.mkdir(exist_ok=False)
    protocols = dict(
        seed=seed,
        sampling=sampling,
        cache=cache.provenance,
        classifier=ci["sha256"],
        pretrained=info["sha256"],
        head=file_hash(last_ckpt),
        train=payload["protocol"],
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        n=len(ids),
        test_ids=ids,
        timing=timing,
    )
    (out / "protocol.json").write_text(json.dumps(protocols, indent=2), encoding="utf8")
    t0 = time.perf_counter()
    with (out / "pred.csv").open("w", encoding="utf8", newline="") as file:
        writer = None
        for i in range(0, len(indices), 10):
            xx, y, keys = zip(*(data[j] for j in indices[i : i + 10]))
            x = torch.stack(xx).to(device)
            labels = torch.tensor(y, device=device)
            t = torch.full((len(x),), 179, device=device, dtype=torch.long)
            noise = torch.randn(x.shape, device=device, generator=gen)
            props = descriptors(x)
            inputs = {"clean": x}
            inputs.update(
                {c["algorithm"]: cache.batch(c["name"], x, labels, keys) for c in cases}
            )
            for name, image in inputs.items():
                state = process.q_sample(2 * image - 1, t, noise=noise)
                base = refine_reverse(pur, state, image, None, pur.steps).clamp(0, 1)
                if i == 0 and name == "clean":
                    official = ((pur._reverse(state) + 1) * 0.5).clamp(0, 1)
                    torch.testing.assert_close(base, official, atol=1e-5, rtol=1e-5)
                result = {
                    "raw": image,
                    "base": base,
                    "post": (base - 2 * reference(image)).clamp(0, 1),
                }
                if timing:
                    for mode, weights in timing.items():
                        result[mode] = refine_reverse(
                            pur,
                            state,
                            image,
                            head["geometry"],
                            pur.steps,
                            weights=weights,
                        ).clamp(0, 1)
                else:
                    for mode, adapter in head.items():
                        result[mode] = refine_reverse(
                            pur, state, image, adapter, pur.steps
                        ).clamp(0, 1)
                for mode, output in result.items():
                    pred = classifier(output).argmax(1).tolist()
                    desc = descriptors(output)
                    bright = (desc["bright"] * props["bright"]).sum(1).tolist()
                    dark = (desc["dark"] * props["dark"]).sum(1).tolist()
                    edit = (
                        (output - base)
                        .square()
                        .mean((1, 2, 3))
                        .sqrt()
                        .mul(255)
                        .tolist()
                    )
                    for j, sid in enumerate(keys):
                        row = dict(
                            sample=sid,
                            source=name,
                            method=mode,
                            label=y[j],
                            pred=pred[j],
                            own_bright=bright[j],
                            own_dark=dark[j],
                            edit_rms=edit[j],
                        )
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
            file.flush()
            print(i + len(keys), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
