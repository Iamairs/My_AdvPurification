"""Check two independently trained targets and their own immutable transfer inputs."""

import importlib.util
from importlib.metadata import version

import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs


def setup(cfg):
    spec = cfg["cross"]
    destination = resolve_path(spec["output"])
    destination.mkdir(exist_ok=True, parents=True)
    return spec, destination


def load(cfg, name, ds, device):
    spec, _ = setup(cfg)
    path = resolve_path(spec["implementation"])
    mod = importlib.util.spec_from_file_location("advdetect_regional_mstar", path)
    if file_hash(path) != spec["file_sha256"] or mod is None:
        raise ValueError("My_AdvDetect classifier implementation differs")
    module = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(module)
    clf = spec["classifiers"][name]
    ckpt = resolve_path(clf["checkpoint"])
    if file_hash(ckpt) != clf["sha256"]:
        raise ValueError("Unrecognized target classifier")
    state = torch.load(ckpt, weights_only=True, map_location="cpu")
    if (
        state["architecture"] != clf["architecture"]
        or state["class_names"] != ds.classes
        or state["class_to_index"] != ds.class_to_idx
        or state["dataset_manifest_sha256"] != ds.manifest_sha256
        or state["image_size"] != 128
        or state["normalization_std"] <= 0
    ):
        raise ValueError("Unexpected model metadata")
    model = module.MstarClassifier(state).to(device).eval().requires_grad_(False)
    return model, dict(
        clf, mean=state["normalization_mean"], std=state["normalization_std"]
    )


def observations(cfg, name, device="cuda"):
    spec, _ = setup(cfg)
    ds = make_dataset(cfg, "test")
    model, info = load(cfg, name, ds, device)
    cases = [
        dict(case, cache_group=name + "/" + case["cache_group"].split("/", 1)[1])
        for case in cfg["attacks"]
    ]
    cache = MstarStandardAttackInputs(
        cfg["evaluation"]["standard_mstar_attack_run"], ds, cases, info
    )
    x, labels, ids = zip(*ds)
    x, y = torch.stack(x), torch.tensor(labels)
    views = {"clean": x}
    counts = {}
    for case in cases:
        key = case["algorithm"]
        m = read(cache.path / case["cache_group"] / "manifest.json")
        if (
            m["model"] != name
            or m["epsilon_pixels"] != 8
            or counts.get("clean", m["clean_correct"]) != m["clean_correct"]
        ):
            raise ValueError("Inconsistent source records")
        counts["clean"] = m["clean_correct"]
        counts[key] = m["adv_correct"]
        views[key] = cache.batch(case["name"], x, y, ids)
    _, base = adaptive_setup(cfg)
    primary = read(base / "primary/protocol.json")
    if primary["data"] != dataset_fingerprint(ds) or primary["views"] != list(views):
        raise ValueError("Different source observations")
    desired = primary["ids"]
    lookup = {sid: i for i, sid in enumerate(ids)}
    indices = [lookup[sid] for sid in desired]
    if len(set(indices)) != 2225 or set(ids) - set(desired) != set(primary["excluded"]):
        raise ValueError("Different cohort")
    meta = {
        "name": name,
        "classifier": info,
        "ids": desired,
        "views": list(views),
        "data": primary["data"],
        "batch": primary["batch"],
        "excluded": primary["excluded"],
        "cache": cache.provenance,
        "data_source": spec["commit"],
        "implementation": spec["file_sha256"],
        "torch": str(torch.__version__),
        "timm": version("timm"),
        "expected": counts,
        "cache_count": len(ids),
        "primary": file_hash(base / "primary/protocol.json"),
        "scope": "own frozen classifier and its cached test inputs",
    }
    return model, views, y, indices, meta


@torch.no_grad()
def verified(cfg, name):
    model, views, y, indices, meta = observations(cfg, name)
    batch = meta["batch"]
    for key, tensor in views.items():
        logits = torch.cat([model(x.cuda()).cpu() for x in tensor.split(batch)])
        count = int((logits.argmax(1) == y).sum())
        if count != meta["expected"][key] or not logits.isfinite().all():
            raise ValueError(
                f"Unexpected raw {name} {key} {count} vs {meta['expected'][key]}"
            )
    return model, {k: v[indices] for k, v in views.items()}, y[indices], meta


def main():
    torch.set_num_threads(3)
    cfg = config()
    spec, root = setup(cfg)
    for name in spec["classifiers"]:
        model, views, _, meta = verified(cfg, name)
        x = views["clean"][:2].cuda().requires_grad_()
        grad = torch.autograd.grad(model(x).square().mean(), x)[0]
        if not grad.isfinite().all() or grad.norm() <= 0:
            raise ValueError("Invalid classifier gradients")
        meta["input_gradient"] = grad.norm().item()
        record(root / f"identity_{name}.json", meta)
        print(
            name,
            meta["expected"],
            "all",
            meta["cache_count"],
            "subset",
            len(meta["ids"]),
            "grad",
            meta["input_gradient"],
            flush=True,
        )


if __name__ == "__main__":
    main()
