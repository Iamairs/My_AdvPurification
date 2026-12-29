"""Same noise prediction across subtraction strengths, including a train-calibrated zero projection."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import first_geometry as fg, first_local, inference, readout, resources, sampled
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from scripts.research.diffpure.mstar_linear.describe_first import DOC, FOLDER, layers, save
from scripts.research.diffpure.mstar_linear.probe_first import training_data
from scripts.research.diffpure.mstar_linear.response_first import before_clip, project


def strengths(low, high, training_gain):
    if not (0 < low < high and training_gain < 0):
        raise ValueError("Expected a negative training projection at the higher coefficient")
    zero = high/(1-training_gain)
    if not low < zero < high:
        raise ValueError("Zero outside the proposed interval")
    return {"weak": low, "quarter": .75*low+.25*high, "train_zero": zero, "half": .5*(low+high),
            "three_quarters": .25*low+.75*high, "first": high}


def align(train, reference, x):
    """Channelwise mean or moment matching using only clean training features."""
    centered = x-train.mean(0)
    scale = reference.std(0, unbiased=False)/train.std(0, unbiased=False).clamp_min(1e-5)
    return {"fc": x, "centered": centered+reference.mean(0), "scaled": centered*scale+reference.mean(0)}


@torch.no_grad()
def run(cfg, device, arithmetic):
    path = resolve_path(cfg["linear_retraining"]["output"])/FOLDER/"probe.pt"
    record = read_json(DOC/"protocol.json")
    if file_hash(path) != record["sha256"]:
        raise ValueError("Wrong study cache")
    cache = torch.load(path, weights_only=True, map_location="cpu")
    p = record["protocol"]
    test, inputs, _ = sampled.inputs(cfg)
    clean, pgd, labels, ids = training_data(cfg, read_json(inference.RECORDS/"training.json"))
    train_z = readout.fields(clean, fg.TRAIN_SEED, 48, device)
    z = readout.fields(test.clean, sampled.settings(cfg)["seed"], 48, device)
    if (cache["protocol"] != p or p["arithmetic"] != arithmetic or p["train_ids"] != json_hash(ids)
            or p["test_ids"] != json_hash(test.ids) or not torch.equal(cache["train"], labels)
            or not torch.equal(cache["test"], test.labels) or p["train_field"] != tensor_digest([train_z])
            or p["test_field"] != tensor_digest([z]) or p["archive"]["resnet18"]["sha256"]
            != test.fingerprint["attacks"][sampled.PGD]["sha256"]):
        raise ValueError("Wrong features, training pairs, attacks or fields")
    model, net = inference.load_trained("shared", device)
    low, high = (fg.sigma(model.purifier.process, step) for step in (100, 180))
    base = layers(cache["descriptors"], "train", "raw")[-1]
    head = net.backbone.fc
    original = (head.weight.detach().T.cpu().double(), head.bias.detach().cpu().double())
    observations = {"train": clean, "train_adv": pgd, "clean": test.clean, "pgd": inputs[sampled.PGD]}
    full, noisy = {}, {}
    for role, x in observations.items():
        field = train_z if role.startswith("train") else z
        noisy[role] = x+low*field
        full[role] = before_clip(model.purifier, x, field, 100, 180, device)
    training_gain = project(pgd-clean, full["train_adv"]-full["train"])["mean"]
    delta = observations["pgd"]-test.clean
    rows, predictions = [], {}
    for name, s in strengths(low, high, training_gain).items():
        before = {k: torch.lerp(noisy[k], full[k], s/high) for k in ("train", "clean", "pgd")}
        views = {k: x.clamp(0, 1) for k, x in before.items()}
        pre = project(delta, before["pgd"]-before["clean"])
        diff = views["pgd"]-views["clean"]
        post = project(delta, diff)
        features = {k: torch.cat([fg.features(net, v.to(device))[-1].cpu() for v in x.split(10)]).double()
                    for k, x in views.items()}
        train = features["train"]
        probe = fg.fit(train, labels)
        centers = torch.stack([train[labels == i].mean(0) for i in range(10)])
        row = dict(method=name, n=len(test), coefficient_255=255*s, pre_gain=pre["mean"], post_gain=post["mean"],
                   pre_negative=pre["negative"], post_negative=post["negative"],
                   paired_rms=float(first_local.rms(diff).mean()),
                   pgd_rmse=float(first_local.rms(views["pgd"]-test.clean).mean()),
                   relative_shift=float((features["pgd"]-features["clean"]).norm(dim=1).mean()/torch.pdist(centers).mean()))
        decisions = {}
        for role in ("clean", "pgd"):
            x = features[role]
            scores = {k: fg.scores(original, v) for k, v in align(train, base, x).items()}
            scores["probe"] = fg.scores(probe, x)
            for key, logits in scores.items():
                row[key+"_"+role] = fg.count(logits, test.labels)
                decisions[key+"_"+role] = "".join(map(str, logits.argmax(1).tolist()))
            if name in ("weak", "first") and (
                    decisions["probe_"+role] != record["decisions"][name][role]
                    or decisions["fc_"+role] != record["original_head"][name][role]):
                raise ValueError("Original endpoints not reproduced")
        rows.append(row)
        predictions[name] = decisions
        print(name, row["pre_gain"], row["probe_clean"], row["probe_pgd"], flush=True)
    save(DOC/"sweep.csv", rows)
    atomic_json(DOC/"sweep.json", dict(scope="post_hoc_same_prediction", original=record["sha256"],
                code=file_hash(__file__), training_gain=training_gain, decisions=predictions,
                tables={"sweep": file_hash(DOC/"sweep.csv")}))
    print("complete", len(rows), "peak MiB", round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
