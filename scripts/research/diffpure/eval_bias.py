"""Compare post-diffusion field subtraction on disjoint fixed inputs, one shared noise draw."""

import argparse, csv, json, random, time
from importlib.util import module_from_spec, spec_from_file_location
import torch
from advpur.common.config import ROOT
from advpur.common.data import make_dataset, PairedDataset
from advpur.common.artifacts import file_hash
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.methods.diffpure.sde import SDEPurifier
from advpur.research.diffpure.bias import Bias, box


def load_models(root, dev, include_mixed=False):
    models = {}
    names = ["mean", "detail", "paired_mean", "paired_detail"]
    if include_mixed:
        names.extend(("mixed_mean", "anchor_mean"))
    for name in names:
        where = root / "spatial" / name
        model = Bias(name.endswith("detail"))
        assert (
            file_hash(where / "bias.pt")
            == json.loads((where / "train.json").read_text(encoding="utf8"))["sha256"]
        )
        model.load_state_dict(
            torch.load(where / "bias.pt", map_location="cpu", weights_only=True)
        )
        models[name] = model.eval().to(dev)
    return models


def variants(x, z, models):
    yield "raw", x
    yield "base", z
    yield "clipped", z.clamp(0, 1)
    for mode, m in models.items():
        field = m(x)
        yield mode + "_1", (z - field).clamp(0, 1)
        if mode.endswith("mean") or mode.endswith("_field"):
            yield mode + "_2", (z - 2 * field).clamp(0, 1)
            yield mode + "_shift", (z - 2 * field.roll(32, -1)).clamp(0, 1)
            yield mode + "_alone", (x - 2 * field).clamp(0, 1)
    yield "bandpass", (z - 0.25 * (box(x, 9) - box(x, 33))).clamp(0, 1)


def external_classifier(config, path, data, device):
    # The weights and attack caches come from My_AdvDetect. Use its own normalization and architecture.
    factory = ROOT / config["paths"]["advdetect"] / "src/advdetect/models/mstar.py"
    spec = spec_from_file_location("_mstar_classifier_for_bias", factory)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    path = ROOT / path
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["dataset_version"] == data.dataset_version
    assert payload["dataset_manifest_sha256"] == data.manifest_sha256
    assert (
        payload["class_names"] == data.classes
        and payload["class_to_index"] == data.class_to_idx
    )
    classifier = module.MstarClassifier(payload).eval().to(device)
    return classifier, {
        "sha256": file_hash(path),
        "architecture": classifier.architecture,
        "factory_sha256": file_hash(factory),
    }


def select(data, meta, n, offset):
    excluded = set(meta["samples"])
    groups = [[] for _ in data.classes]
    order = list(range(len(data)))
    random.Random(20261220).shuffle(order)
    for i in order:
        row = data.records[i]
        if row["output"] not in excluded:
            groups[data.classes.index(row["class"])].append(i)
    assert min(map(len, groups)) >= offset + n
    return [g[j] for j in range(offset, offset + n) for g in groups]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--per-class", type=int, default=40)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--val-pairs")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--classifier")
    p.add_argument("--cache-family", choices=("mobilenet_v1", "vit_tiny_patch16"))
    p.add_argument("--sde", action="store_true")
    p.add_argument(
        "--teacher",
        type=int,
        metavar="STEPS",
        help="Evaluate the final checkpoint of the matched-target run.",
    )
    args = p.parse_args()
    if bool(args.classifier) != bool(args.cache_family) or (
        args.val_pairs and args.classifier
    ):
        p.error("Specify classifier and cache family together for fixed test inputs.")
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    dev = torch.device("cuda")
    torch.set_num_threads(3)
    models = load_models(root, dev, include_mixed=args.mixed)
    teacher_info = None
    if args.teacher:
        checkpoint = root / "spatial" / f"teacher_{args.teacher}" / "last.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert (
            state["step"] == args.teacher
            and state["protocol"]["teacher"] == meta["checkpoint"]
        )
        teacher_info = {"sha256": file_hash(checkpoint), "protocol": state["protocol"]}
        nets = torch.nn.ModuleDict(
            {k: Bias(False) for k in ("input_field", "output_field")}
        )
        nets.load_state_dict(state["nets"])
        models.update(nets.eval().to(dev).items())
    data = make_dataset(c, "val" if args.val_pairs else "test")
    if args.classifier:
        clf, ci = external_classifier(c, args.classifier, data, dev)
    else:
        clf, ci = load_classifier(
            c["paths"]["base_classifier"], dev, expected_classes=data.classes
        )
        assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    cases = c["attacks"]
    if args.cache_family:
        cases = [
            dict(
                case,
                cache_group=f"{args.cache_family}/{case['cache_group'].split('/', 1)[1]}",
            )
            for case in cases
        ]
    clf.eval()
    if args.val_pairs:
        paired = PairedDataset(data, ROOT / args.val_pairs)
        indices = list(range(len(data)))
        tag = "val"
        cache_info = file_hash(ROOT / args.val_pairs / "manifest.json")
    else:
        cache = MstarStandardAttackInputs(
            c["evaluation"]["standard_mstar_attack_run"], data, cases, ci
        )
        indices = select(data, meta, args.per_class, args.offset)
        tag = f"test_{args.offset}_{args.per_class}"
        cache_info = cache.provenance
        if args.cache_family:
            tag = f"{args.cache_family}_{tag}"
    model, process, info = load_diffusion(c, dev)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(c["purification"], sampler="ddim", sampling_steps=5, ddim_eta=0.0)
    pur = DiffusionPurifier(model, process, c["diffusion"]["model"], sampling).eval()
    assert pur.nfe == 5 and pur.noise_steps == 120
    if args.sde:
        sampling = c["purification"]
        tag = "sde_" + tag
        pur = SDEPurifier(model, c["diffusion"]["model"], sampling).eval()
        assert pur.nfe == 120 and not pur.rand_t and pur.output_correction is None
    if args.teacher:
        tag = "teacher_" + tag
    if args.mixed:
        tag = "mixed_" + tag
    seed = meta["seed"]
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = root / "spatial" / tag
    out.mkdir(exist_ok=False)
    (out / "protocol.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                sampling=sampling,
                cache=cache_info,
                checkpoint=info["sha256"],
                classifier=ci["sha256"],
                classifier_factory=ci.get("factory_sha256"),
                n=len(indices),
                excluded=meta["samples"],
                teacher=teacher_info,
                field_models={
                    name: file_hash(root / "spatial" / name / "bias.pt")
                    for name in models
                    if not name.endswith("_field")
                },
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    start = time.perf_counter()
    with (out / "pred.csv").open("w", encoding="utf8", newline="") as f:
        writer = None
        for i in range(0, len(indices), 10):
            batch = indices[i : i + 10]
            x, y, ids = zip(*(data[j] for j in batch))
            x = torch.stack(x).to(dev)
            y = torch.tensor(y, device=dev)
            inputs = {"clean": x}
            if args.val_pairs:
                inputs["pgd10"] = torch.stack([paired[j][1] for j in batch]).to(dev)
            else:
                for case in cases:
                    inputs[case["algorithm"]] = cache.batch(case["name"], x, y, ids)
            noise = torch.randn(x.shape, device=dev, generator=gen)
            for key, v in inputs.items():
                t = torch.full((len(v),), 119, device=dev, dtype=torch.long)
                if args.sde:
                    z = pur(v, noise=noise, brownian_entropy=seed + i)
                    torch.save(
                        dict(ids=ids, x=v.cpu(), z=z.cpu()), out / f"{key}_{i:03}.pt"
                    )
                else:
                    state = process.q_sample(2 * v - 1, t, noise=noise)
                    z = ((pur._reverse(state) + 1) * 0.5).clamp(0, 1)
                outputs = {
                    name: clf(img).argmax(1).tolist()
                    for name, img in variants(v, z, models)
                }
                for j, k in enumerate(ids):
                    row = dict(
                        sample=k,
                        source=key,
                        label=int(y[j]),
                        **{a: b[j] for a, b in outputs.items()},
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
            f.flush()
            if i % (20 if args.sde else 100) == 0 or i + 10 >= len(indices):
                print(
                    tag,
                    i + len(batch),
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
