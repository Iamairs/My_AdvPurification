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
from advpur.research.diffpure.step_geometry import (
    StepCorrection,
    refine_reverse,
    ddim_steps,
    gain_schedule,
    action_matched_weights,
)

from aspect_bias import descriptors
from advpur.research.diffpure.aspect_profile import match_energy, profile_update
from eval_profile_interval import raw_references
from eval_bias import load_models, select


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--trained-steps", type=int, default=1000)
    p.add_argument("--offset", type=int, default=154)
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--timing-count", type=int, default=30)
    p.add_argument(
        "--transport",
        action="store_true",
        help="Match direct transition gain and limit RMS injection",
    )
    p.add_argument(
        "--detail",
        action="store_true",
        help="Apply the late geometry-only head together with frozen post correction",
    )
    p.add_argument("--detail-per-class", type=int, default=32)
    p.add_argument("--detail-steps", type=int, default=500)
    p.add_argument("--match-observed", action="store_true")
    args = p.parse_args()
    if args.match_observed and not (args.transport and args.timing_count == 30):
        p.error("--match-observed requires the prior 30-chip transport study")
    if args.detail and args.timing:
        p.error("Use the detail head and the timing study separately")
    if args.transport and not args.timing:
        p.error("--transport requires --timing")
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
    head = None
    last_ckpt = None
    payload = None
    if not args.detail:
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
    detail, detail_meta = None, None
    if args.detail:
        loc = (
            root
            / "spatial"
            / f"detail_geometry_{args.detail_per_class}_{args.detail_steps}"
            / "last.pt"
        )
        detail_meta = torch.load(loc, map_location="cpu", weights_only=True)
        frozen = detail_meta["protocol"]
        assert frozen["pretrained"] == info["sha256"]
        assert frozen["anchor"] == file_hash(root / "spatial/anchor_mean/bias.pt")
        assert args.detail_steps == detail_meta["step"]
        detail = StepCorrection(cap=frozen["cap"], detail_only=True).to(device).eval()
        detail.load_state_dict(detail_meta["state"])
    indices = select(data, meta, args.per_class, args.offset)
    assert len(indices) == len(set(indices))
    timing = None
    if args.timing:
        if not 1 <= args.timing_count <= len(indices):
            p.error("--timing-count must fit the selected cohort")
        indices = indices[: args.timing_count]
        timing = {
            "early": [0.0] * 10 + [1.0] * 10,
            "late": [1.0] * 10 + [0.0] * 10,
            "spread": [0.5] * 20,
        }
    transport_gain = gain_schedule(pur, ddim_steps(pur.noise_steps, pur.steps))
    budgets = {}
    if args.transport:
        early = timing["early"]
        late = timing["late"]
        target_gain = sum(k * w for k, w in zip(transport_gain, early))
        timing = dict(
            early=early,
            matched_late=action_matched_weights(late, transport_gain, target_gain),
            budgeted_late=late,
        )
        budgets["budgeted_late"] = 2 / 255
    ids = [data.records[i]["output"] for i in indices]
    empirical_budgets = {}
    if args.match_observed:
        prior_dir = (
            root
            / "spatial"
            / f"step_geometry_test_{args.offset}_{args.per_class}_timing_transport"
        )
        prior = json.loads((prior_dir / "protocol.json").read_text(encoding="utf8"))
        assert prior["test_ids"] == ids and prior["head"] == file_hash(last_ckpt)
        with (prior_dir / "pred.csv").open(encoding="utf8") as stream:
            empirical_budgets = {
                (r["source"], r["sample"]): float(r["direct_action_rms"]) / 255
                for r in csv.DictReader(stream)
                if r["method"] == "early"
            }
        assert len(empirical_budgets) == 3 * len(ids)
        timing = {"observed_late": [1.0] * 10 + [0.0] * 10}
        budgets = {}
    if detail is not None:
        refs = raw_references(root, data, set(ids))
    else:
        refs = {}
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
    if detail is not None:
        previous_path = root / "spatial/step_geometry_test_154_12/pred.csv"
        with previous_path.open(encoding="utf8") as stream:
            previous = {r["sample"] for r in csv.DictReader(stream)}
        assert not previous.intersection(ids)
    seed = meta["seed"]
    gen = torch.Generator(device=device).manual_seed(seed)
    out = root / "spatial" / f"step_geometry_test_{args.offset}_{args.per_class}"
    if timing:
        suffix = (
            "_timing" if args.timing_count == 30 else f"_timing_{args.timing_count}"
        )
        out = out.with_name(
            out.name + suffix + ("_transport" if args.transport else "")
        )
    if args.detail:
        out = out.with_name(out.name + "_detail")
    if args.match_observed:
        out = out.with_name(out.name + "_observed")
    out.mkdir(exist_ok=False)
    protocols = dict(
        seed=seed,
        sampling=sampling,
        cache=cache.provenance,
        classifier=ci["sha256"],
        pretrained=info["sha256"],
        head=file_hash(last_ckpt) if last_ckpt else None,
        detail=(
            dict(
                sha256=file_hash(loc),
                protocol=detail_meta["protocol"],
                budget_rms=1 / 255,
            )
            if args.detail
            else None
        ),
        train=payload["protocol"] if payload else detail_meta["protocol"],
        anchor=file_hash(root / "spatial/anchor_mean/bias.pt"),
        n=len(ids),
        test_ids=ids,
        timing=timing,
        transport_gain=transport_gain,
        budgets=budgets,
        budget_source=(
            file_hash(prior_dir / "pred.csv") if args.match_observed else None
        ),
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
                charges = {}
                if detail is not None:
                    prior, action = refine_reverse(
                        pur,
                        state,
                        image,
                        detail,
                        pur.steps,
                        weights=[1.0] * 10 + [0.0] * 10,
                        budget=1 / 255,
                        return_action=True,
                    )
                    assert torch.all(action <= 1 / 255 + 1e-7)
                    field = 2 * reference(image)
                    tracked = (prior.clamp(0, 1) - field).clamp(0, 1)
                    after = result["post"]
                    change = tracked - after
                    diff = detail(image, base, torch.zeros_like(t))
                    simple = profile_update(image, after)
                    result["detail_late_post"] = tracked
                    result["detail_final_post"] = (
                        after + match_energy(diff, change)
                    ).clamp(0, 1)
                    result["profile_equal_rms"] = (
                        after + match_energy(simple, change)
                    ).clamp(0, 1)
                    charges["detail_late_post"] = (255 * action).tolist()
                elif timing:
                    for mode, weights in timing.items():
                        budget = budgets.get(mode)
                        if mode == "observed_late":
                            budget = x.new_tensor(
                                [empirical_budgets[name, sid] for sid in keys]
                            )
                        y_t, action = refine_reverse(
                            pur,
                            state,
                            image,
                            head["geometry"],
                            pur.steps,
                            weights=weights,
                            budget=budget,
                            return_action=True,
                        )
                        if budget is not None:
                            assert torch.all(action <= budget + 1e-7)
                        result[mode] = y_t.clamp(0, 1)
                        charges[mode] = (255 * action).tolist()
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
                            direct_action_rms=(
                                charges[mode][j] if mode in charges else ""
                            ),
                            near_bright=(
                                float(
                                    desc["bright"][j]
                                    @ refs[sid]["bright"][0].to(device)
                                )
                                if sid in refs
                                else ""
                            ),
                            near_dark=(
                                float(desc["dark"][j] @ refs[sid]["dark"][0].to(device))
                                if sid in refs
                                else ""
                            ),
                        )
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
            file.flush()
            print(i + len(keys), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
