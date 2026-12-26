"""Strict cross-reader datasets. All perturbed inputs are previous fixed archives."""
import argparse
from pathlib import Path
import numpy as np
import torch

import study as s
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.research.diffpure.shared_restore import readers
from audit_transport_geometry import mobile_classifier

RUN = ("20261201_213617_mstar-standard-attacks_560392", "20261204_214837_mstar-standard-attacks_4565e5",
       "20261204_224330_mstar-standard-attacks_2d2619")
MODELS = {
    "res": ("resnet18", 0), "mob": ("mobilenet_v1", 0), "vit": ("vit_tiny_patch16", 0),
    "swin": ("swin_t", 1), "vgg": ("vgg19", 2),
}
ROOT = s.paths.ROOT/"outputs/mstar_standard_attacks"
DEST = s.DOC/"panel"
VIEWS = ("clean", *(m+"8_"+a for m in MODELS for a in ("pgd", "autoattack")))


def checkpoint(spec, name):
    key, run = MODELS[name]
    folder = ROOT/RUN[run]/key/"pgd_8_255"
    ref = s.read(folder/"manifest.json")
    path = Path(spec["classifier"]["path"]).parent/Path(ref["checkpoint"].replace("\\", "/")).name
    if not path.is_file() or s.sha(path) != ref["checkpoint_sha256"]:
        raise ValueError(f"Need the archived {name} checkpoint with SHA-256 {ref['checkpoint_sha256']}")
    return path, dict(architecture=ref["architecture"], sha256=ref["checkpoint_sha256"])


def network(spec, name, device):
    path, ref = checkpoint(spec, name)
    if name == "res":
        if ref["sha256"] != spec["classifier"]["sha256"]:
            raise ValueError("Unexpected guiding classifier")
        return s.paths.classifier(spec, device)
    if name == "mob":
        obj = mobile_classifier(path, spec, ref["sha256"])
    else:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        if (ck["architecture"] != ref["architecture"] or ck["image_size"] != 128
                or ck["class_names"] != spec["classifier"]["classes"]
                or ck["dataset_manifest_sha256"] != spec["classifier"]["dataset_manifest_sha256"]
                or ck["dataset_version"] != spec["classifier"]["dataset_version"]
                or any(abs(ck["normalization_"+k]-spec["classifier"][k]) > 1e-6 for k in ("mean", "std"))):
            raise ValueError(f"Wrong classifier meta for {name}")
        obj = readers.independent(ref["architecture"], ck)
    return obj.to(device).eval().requires_grad_(False)


def inputs(spec, ds, ids, y, clean, name):
    model, run = MODELS[name]
    path, ref = checkpoint(spec, name)
    root = ROOT/RUN[run]
    cases = []
    for case in spec["config"]["attacks"]:
        algo = case["algorithm"]
        cases.append(dict(case, name=name+"8_"+algo, cache_group=f"{model}/{algo}_8_255"))
    source = MstarStandardAttackInputs(root, ds, cases, ref)
    order = np.array([source.indices[k] for k in ids])
    expected, result, score_hashes = {}, {"clean": clean}, {}
    for case in cases:
        rt = case["name"]
        result[rt] = source.batch(rt, clean, y, ids)
        folder = root/case["cache_group"]
        record = s.read(folder/"manifest.json")
        file = folder/"scores.npz"
        score_hashes[rt] = s.sha(file)
        if score_hashes[rt] != record["scores_sha256"]:
            raise ValueError(f"Mismatched scores for {rt}")
        with np.load(file, allow_pickle=False) as scores:
            before, after = [torch.as_tensor(scores[k+"_predictions"][order]) for k in ("clean", "adv")]
            if (not np.array_equal(scores["sample_ids"][order], order)
                    or not np.array_equal(scores["labels"][order], y.numpy())
                    or int((after == y).sum()) != record["adv_correct"]
                    or int((before == y).sum()) != record["clean_correct"]
                    or not torch.equal(expected.setdefault("clean", before), before)):
                raise ValueError("Archived order or counts disagree")
            expected[rt] = after
    meta = dict(source.provenance, architecture=ref["architecture"], scores=score_hashes, filename=path.name)
    meta["path"] = root.relative_to(s.paths.ROOT).as_posix()
    return result, expected, meta


def pack():
    info = s.read(DEST/"protocol.json")
    if info["code"] != s.signatures(__file__, readers.__file__):
        raise ValueError("Panel code changed")
    return s.load(s.ROOT/"panel.pt", [s.json_hash(info)])


def prepare(spec):
    ds = s.paths.split(spec, "test")
    ids, y, previous, _ = s.cohort(spec, "test", "cpu")
    groups, expected, views = {}, {}, {}
    for name in MODELS:
        part, target, info = inputs(spec, ds, ids, y, previous["clean"], name)
        expected[name], groups[name] = target, info
        for rt, v in part.items():
            if rt in previous:
                torch.testing.assert_close(previous[rt], v, rtol=0, atol=0)
            views[rt] = v
        print(name, info["architecture"], {k: int((v == y).sum()) for k, v in target.items()})
    if tuple(views) != VIEWS:
        raise ValueError("Missing or repeated route")
    settings = dict(data=s.PARENT, ids=s.json_hash(ids), labels=s.json_hash(y.tolist()), groups=groups,
                    code=s.signatures(__file__, readers.__file__), n=len(y), routes=list(VIEWS))
    s.paths.write_once(DEST/"protocol.json", settings)
    path, key = s.ROOT/"panel.pt", [s.json_hash(settings)]
    if not s.valid(path, key):
        s.save(path, dict(ids=ids, y=y, expected=expected, views=views), key)


@torch.no_grad()
def verify(spec, device, pilot):
    data = pack()
    reports, differences = [], []
    for name, targets in data["expected"].items():
        model = network(spec, name, device)
        for rt, recorded in targets.items():
            x = data["views"][rt]
            idx = torch.arange(0, len(x), 61) if pilot else torch.arange(len(x))
            pred = torch.cat([model(x[i].to(device)).argmax(1).cpu() for i in idx.split(20)])
            diff = (pred != recorded[idx]).nonzero().flatten().tolist()
            for i in diff:
                differences.append(dict(reader=name, route=rt, sample=data["ids"][idx[i]], actual=int(pred[i]),
                                        prior=int(recorded[idx[i]]), label=int(data["y"][idx[i]])))
            reports.append(dict(reader=name, route=rt, n=len(idx), correct=int((pred == data["y"][idx]).sum()),
                                recorded=int((recorded[idx] == data["y"][idx]).sum()), differences=len(diff)))
            print(name, rt, *list(reports[-1].values())[2:], flush=True)
            if len(diff) > (2 if pilot else 6):
                raise ValueError(f"Reader implementation mismatch {name} on {rt}")
        del model
    if not pilot:
        s.write_rows(DEST/"audit.csv", reports)
        if differences:
            s.write_rows(DEST/"differences.csv", differences)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "pilot", "audit"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    settings = s.setup(args.device)
    if args.action == "prepare":
        prepare(settings)
    else:
        verify(settings, args.device, args.action == "pilot")
