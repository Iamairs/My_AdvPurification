"""Decompose DDIM state changes into carry, frozen U-Net response, and direct edit."""

import argparse
import csv
import json

import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.step_geometry import (
    StepCorrection,
    ddim_steps,
    ddim_transition,
    gain_schedule,
)


def rms(x):
    return x.flatten(1).norm(dim=1) * 255 / x[0].numel() ** 0.5


def next_state(pur, state, tick, alpha, previous):
    t = torch.full((len(state),), tick, device=state.device, dtype=torch.long)
    clean = pur.process.p_mean_variance(pur.noise_model, state, t, clip_denoised=True)[
        "pred_xstart"
    ]
    return t, clean, ddim_transition(state, clean, alpha, previous)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace
    stage = root / "spatial"
    src = stage / "step_geometry_test_154_12_timing_transport"
    trial = json.loads((src / "protocol.json").read_text(encoding="utf8"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    dev = torch.device("cuda")
    torch.set_num_threads(3)
    data = make_dataset(config, "test")
    _, ci = load_classifier(
        config["paths"]["base_classifier"], dev, expected_classes=data.classes
    )
    assert ci["sha256"] == trial["classifier"]
    cache = MstarStandardAttackInputs(
        config["evaluation"]["standard_mstar_attack_run"], data, config["attacks"], ci
    )
    model, process, info = load_diffusion(config, dev)
    assert info["sha256"] == trial["pretrained"]
    filename = stage / "step_geometry_1000/last.pt"
    assert file_hash(filename) == trial["head"]
    ckpt = torch.load(filename, map_location="cpu", weights_only=True)
    head = StepCorrection().eval().to(dev)
    head.load_state_dict(
        {
            k.removeprefix("geometry."): v
            for k, v in ckpt["heads"].items()
            if k.startswith("geometry.")
        }
    )
    pur = DiffusionPurifier(
        model, process, config["diffusion"]["model"], trial["sampling"]
    ).eval()
    timeline = ddim_steps(pur.noise_steps, pur.steps)
    gain = gain_schedule(pur, timeline)
    shapes = trial["timing"]
    index = {r["output"]: i for i, r in enumerate(data.records)}
    expected = trial["test_ids"][:10]
    images, labels, ids = zip(*(data[index[key]] for key in expected))
    x = torch.stack(images).to(dev)
    y = torch.tensor(labels, device=dev)
    initial_t = torch.full((len(x),), timeline[-1], device=dev, dtype=torch.long)
    generator = torch.Generator(device=dev).manual_seed(trial["seed"])
    gaussian = torch.randn(x.shape, device=dev, generator=generator)
    views = {"clean": x}
    views.update(
        {c["algorithm"]: cache.batch(c["name"], x, y, ids) for c in config["attacks"]}
    )
    rows = []
    for source, image in views.items():
        baseline = [None] * 20
        start = process.q_sample(2 * image - 1, initial_t, noise=gaussian)
        state = start
        for j in reversed(range(len(timeline))):
            alpha = process.alphas_cumprod[timeline[j]]
            previous = process.alphas_cumprod[timeline[j - 1]] if j else 1.0
            t, clean, update = next_state(pur, state, timeline[j], alpha, previous)
            baseline[j] = (state, clean, update)
            state = update
        for method, phase in shapes.items():
            state = start
            accumulated_direct = torch.zeros_like(state)
            accumulated_response = torch.zeros_like(state)
            limit = trial["budgets"].get(method)
            total_gain = sum(k * w for k, w in zip(gain, phase))
            for j in reversed(range(len(timeline))):
                initial, base_clean, base_next = baseline[j]
                alpha = process.alphas_cumprod[timeline[j]]
                previous = process.alphas_cumprod[timeline[j - 1]] if j else 1.0
                t, clean, unmodified = next_state(
                    pur, state, timeline[j], alpha, previous
                )
                estimate = (clean + 1) * 0.5
                edit = (estimate + phase[j] * head(image, estimate, t)).clamp(
                    0, 1
                ) - estimate
                if limit is not None:
                    current = rms(edit) / 255
                    scale = (
                        limit * phase[j] / total_gain / current.clamp_min(1e-12)
                    ).clamp(max=1)
                    edit = edit * scale[:, None, None, None]
                updated = ddim_transition(state, clean + 2 * edit, alpha, previous)
                carry = ((1 - float(previous)) / (1 - float(alpha))) ** 0.5
                transport = carry * (state - initial) * 0.5
                response = gain[j] * (clean - base_clean) * 0.5
                direct = gain[j] * edit
                delta = (updated - base_next) * 0.5
                torch.testing.assert_close(
                    delta, transport + response + direct, atol=1e-6, rtol=1e-4
                )
                accumulated_direct = carry * accumulated_direct + direct
                accumulated_response = carry * accumulated_response + response
                torch.testing.assert_close(
                    delta,
                    accumulated_direct + accumulated_response,
                    atol=1e-6,
                    rtol=1e-4,
                )
                stats = {
                    "carry_rms": rms(transport),
                    "response_rms": rms(response),
                    "direct_rms": rms(direct),
                    "accumulated_direct_rms": rms(accumulated_direct),
                    "accumulated_response_rms": rms(accumulated_response),
                    "total_rms": rms(delta),
                }
                for i, key in enumerate(ids):
                    rows.append(
                        dict(
                            source=source,
                            method=method,
                            sample=key,
                            time=timeline[j],
                            **{name: v[i].item() for name, v in stats.items()},
                        )
                    )
                state = updated
    out = stage / "step_transport_trace.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
