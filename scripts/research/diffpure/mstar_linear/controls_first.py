"""Fixed-input, post-hoc controls for clean bias, instance identity and noise coupling."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import cross_read as cr, first_controls as ctl, first_geometry as fg
from advpur.research.diffpure.mstar_linear import inference, readout, resources, sampled
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from advpur.research.diffpure.reference_mechanism.image_measures import measures
from scripts.research.diffpure.mstar_linear.describe_first import DOC, FOLDER, TAGS, layers, save
from scripts.research.diffpure.mstar_linear.probe_first import training_data


@torch.no_grad()
def gather(pur, net, x, field, device, *, keep_images=False):
    result = defaultdict(lambda: defaultdict(list))
    for image, noise in zip(x.split(10), field.split(10), strict=True):
        for stage, v in ctl.views(pur, image.to(device), noise.to(device)).items():
            out = result[stage]
            h = fg.features(net, v)[-1]
            out["feature"].append(h.cpu())
            out["fc"].append(net.backbone.fc(h).argmax(1).cpu())
            out["grid"].append(F.avg_pool2d(v, 8).flatten(1).cpu())
            if keep_images:
                out["image"].append(v.cpu())
    return {k: {name: torch.cat(v) for name, v in data.items()} for k, data in result.items()}


def probe_rows(tracks, baseline):
    labels, training, pack = baseline["test"], baseline["train"], baseline["descriptors"]
    rows, decisions, scores = [], {}, {}
    for tag in ctl.STAGES:
        f = {k: block[tag]["feature"].double() for k, block in tracks.items()}
        if tag in TAGS:
            for role in ("train", "clean", cr.RESNET):
                torch.testing.assert_close(f[role], layers(pack, role, tag)[-1], rtol=1e-5, atol=1e-5)
        probe = fg.fit(f["train"], training)
        pred = {k: fg.scores(probe, x) for k, x in f.items() if k != "train"}
        scores[tag] = pred["clean"], pred[cr.RESNET]
        decisions[tag] = {k: "".join(map(str, v.argmax(1).tolist())) for k, v in pred.items()}
        centers = torch.stack([f["train"][training == i].mean(0) for i in range(10)])
        separation = torch.pdist(centers).mean()
        for role in ("clean_other", cr.RESNET, "pgd_other"):
            def hits(key):
                return int(ctl.identity_hits(tracks["clean"][tag][key], tracks[role][tag][key], labels).sum())
            query = pred[role]
            agreement = int((pred["clean"].argmax(1) == query.argmax(1)).sum())
            shift = (f["clean"]-f[role]).norm(dim=1).mean()
            rows.append(dict(stage=tag, query=role, n=len(labels), clean=fg.count(pred["clean"], labels),
                             correct=fg.count(query, labels), original_fc=int((tracks[role][tag]["fc"] == labels).sum()),
                             same=agreement, relative_shift=float(shift/separation), identity_feature=hits("feature"),
                             identity_grid=hits("grid")))
    for tag in ("ddim10", "ddim20"):
        probe = fg.fit(layers(pack, "train", tag)[-1], training)
        scores[tag] = tuple(fg.scores(probe, layers(pack, role, tag)[-1]) for role in ("clean", cr.RESNET))
    # Keep the seven original treatments as the common set, independent of new baselines.
    common = ctl.common_margins({k: scores[k] for k in TAGS}, labels)
    return rows, common, decisions


@torch.no_grad()
def oracle_rows(tracks, labels, net, device):
    clean, pgd = tracks["clean"], tracks[cr.RESNET]
    x, a = clean["raw"]["image"], pgd["raw"]["image"]
    rows = []
    for tag in ctl.STAGES:
        u, v = clean[tag]["image"], pgd[tag]["image"]
        for direction, y in ctl.remove_bias(x, a, u, v).items():
            # The original ResNet reads the counterfactual in the original image domain.
            pred = torch.cat([net(batch.to(device)).argmax(1).cpu() for batch in y.split(10)])
            if tag == "raw" and direction == "response" and not torch.equal(pred, pgd[tag]["fc"]):
                raise ValueError("Unmatched raw predictions")
            error = measures(y, x)
            if not all(t.isfinite().all() for t in error.values()):
                raise ValueError("Invalid image quality")
            rows.append(dict(stage=tag, direction=direction, n=len(x), correct=int((pred == labels).sum()),
                             **{k: float(v.double().mean()) for k, v in error.items()}))
    return rows


def run(cfg, device, arithmetic):
    path = resolve_path(cfg["linear_retraining"]["output"])/FOLDER/"probe.pt"
    record = read_json(DOC/"protocol.json")
    if file_hash(path) != record["sha256"]:
        raise ValueError("Unexpected first study inputs")
    baseline = torch.load(path, weights_only=True, map_location="cpu")
    protocol = baseline["protocol"]
    test, inputs, _ = cr.inputs(cfg, read_json(inference.RECORDS/"sample200.json"))
    train, _, labels, ids = training_data(cfg, read_json(inference.RECORDS/"training.json"))
    train_z = readout.fields(train, fg.TRAIN_SEED, 48, device)
    field = readout.fields(test.clean, sampled.settings(cfg)["seed"], 48, device)
    other = readout.fields(test.clean, ctl.SECOND_SEED, 48, device)
    if (protocol != record["protocol"] or protocol["train_ids"] != json_hash(ids)
            or protocol["test_ids"] != json_hash(test.ids) or protocol["test_field"] != tensor_digest([field])
            or protocol["train_field"] != tensor_digest([train_z]) or tensor_digest([other]) == protocol["test_field"]
            or protocol["arithmetic"] != arithmetic or not torch.equal(labels, baseline["train"])
            or not torch.equal(test.labels, baseline["test"]) or protocol["archive"] != test.fingerprint["attacks"]):
        raise ValueError("Unmatched study")
    model, net = inference.load_trained("shared", device)
    tracks = {}
    for role, x, z in (("train", train, train_z), ("clean", test.clean, field), (cr.RESNET, inputs[cr.RESNET], field),
                       ("clean_other", test.clean, other), ("pgd_other", inputs[cr.RESNET], other)):
        tracks[role] = gather(model.purifier, net, x, z, device, keep_images=role in ("clean", cr.RESNET))
        print("extracted", role, flush=True)
    rows, common, decisions = probe_rows(tracks, baseline)
    for stage in set(ctl.STAGES).intersection(TAGS):
        for role, k in (("clean", "clean"), (cr.RESNET, "pgd")):
            if decisions[stage][role] != record["decisions"][stage][k]:
                raise ValueError("Did not reproduce the original probe predictions")
    tables = dict(controls=rows, margins=common, oracle=oracle_rows(tracks, test.labels, net, device))
    for key, values in tables.items():
        save(DOC/(key+".csv"), values)
    atomic_json(DOC/"controls.json", dict(scope="post_hoc_matched_and_oracle_controls", original=record["sha256"],
                code={Path(p).name: file_hash(p) for p in (__file__, ctl.__file__)}, second_seed=ctl.SECOND_SEED,
                second_field=tensor_digest([other]), decisions=decisions,
                tables={key: file_hash(DOC/(key+".csv")) for key in tables}))
    print("checked", {k: len(v) for k, v in tables.items()}, "peak MiB", round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
