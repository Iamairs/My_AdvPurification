"""Compare fixed cached inputs across a predefined DDIM compute budget."""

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
from advpur.research.diffpure.bias import box

from eval_bias import load_models, select


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--offset", type=int, default=130)
    parser.add_argument("--per-class", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device("cuda")
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    method = load_models(root, device, include_mixed=True)["anchor_mean"]
    data = make_dataset(config, "test")
    classifier, ci = load_classifier(
        config["paths"]["base_classifier"], device, expected_classes=data.classes
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    cache = MstarStandardAttackInputs(
        config["evaluation"]["standard_mstar_attack_run"], data, config["attacks"], ci
    )
    model, process, info = load_diffusion(config, device)
    assert info["sha256"] == meta["checkpoint"]
    indices = select(data, meta, args.per_class, args.offset)
    seed = meta["seed"]
    schedule = ((60, 20), (120, 5), (120, 20), (120, 40), (180, 20))
    sampling = dict(config["purification"], sampler="ddim", ddim_eta=0)
    purifiers = {
        (t, n): DiffusionPurifier(
            model,
            process,
            config["diffusion"]["model"],
            dict(sampling, noise_steps=t, sampling_steps=n),
        ).eval()
        for t, n in schedule
    }
    assert all(purifiers[key].nfe == key[1] for key in schedule)
    out = root / "spatial" / f"ddim_compute_{args.offset}_{args.per_class}"
    out.mkdir(exist_ok=False)
    results = out / "pred.csv"
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                schedule=schedule,
                sampling=sampling,
                cache=cache.provenance,
                checkpoint=info["sha256"],
                classifier=ci["sha256"],
                anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
                count=len(indices),
                image_ids=[data.records[i]["output"] for i in indices],
                candidate_scale=2,
                bandpass_scale=0.25,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    gen = torch.Generator(device=device).manual_seed(seed)
    start = time.perf_counter()
    with results.open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample",
                "source",
                "label",
                "level",
                "nfe",
                "raw",
                "base",
                "anchor",
                "bandpass",
            ]
        )
        for cut in range(0, len(indices), 10):
            batch = indices[cut : cut + 10]
            images, labels, ids = zip(*(data[i] for i in batch))
            images = torch.stack(images).to(device)
            y = torch.tensor(labels, device=device)
            noise = torch.randn(images.shape, device=device, generator=gen)
            inputs = {"clean": images}
            inputs.update(
                {
                    case["algorithm"]: cache.batch(case["name"], images, y, ids)
                    for case in config["attacks"]
                }
            )
            for source, image in inputs.items():
                field = 2 * method(image)
                control = 0.25 * (box(image, 9) - box(image, 33))
                raw = classifier(image).argmax(1).tolist()
                for level, steps in schedule:
                    t = torch.full(
                        (len(image),), level - 1, device=device, dtype=torch.long
                    )
                    state = process.q_sample(2 * image - 1, t, noise=noise)
                    purified = (
                        (purifiers[level, steps]._reverse(state) + 1) * 0.5
                    ).clamp(0, 1)
                    corrected = (purified - field).clamp(0, 1)
                    filtered = (purified - control).clamp(0, 1)
                    prediction = (
                        classifier(torch.cat((purified, corrected, filtered)))
                        .argmax(1)
                        .view(3, -1)
                        .T.tolist()
                    )
                    for k, sid in enumerate(ids):
                        writer.writerow(
                            [
                                sid,
                                source,
                                labels[k],
                                level,
                                steps,
                                raw[k],
                                *prediction[k],
                            ]
                        )
            file.flush()
            print(cut + len(batch), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
