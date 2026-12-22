"""Isolate the value of predicting the normal response, separately from raw subtraction."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from collect_transport_full import DEFAULT, file_hash, json_hash, load_classifier, read, resolve_path
from audit_transport_geometry import mobile_classifier
from fit_transport_full import batches, clean_data, estimate, features, load_models
from report_transport_full import DOCS, contrast, table, write
from score_transport_full import rms, up


@torch.no_grad()
def transfer(out, dest, mobile):
    """Carry the zero-reference control to new budgets, classifiers and the VP endpoint."""
    spec = read(out / "protocol.json")
    models = load_models(out, spec, "cpu")
    resnet, info = load_classifier(spec["classifier"]["path"], "cpu", spec["classifier"]["classes"])
    if info["sha256"] != spec["classifier"]["sha256"]:
        raise ValueError("Unexpected target")
    expected = read(out / "transfer/protocol.json")["cache"]["mob8"]["classifier_sha256"]
    other = mobile_classifier(resolve_path(mobile), spec, expected)
    records = []
    for stage in ("transfer", "mobile", "vp"):
        net = other if stage == "mobile" else resnet
        archive = table(out, stage)
        root = out / ("vp" if stage == "vp" else "transfer")
        protocol = read(root / "protocol.json")
        if json_hash(protocol) != read(out / f"{stage}.json")["protocol"]:
            raise ValueError("Wrong protocol")
        predictions = defaultdict(list)
        ids = protocol["ids"]
        for j in range(0, len(ids), 10):
            path = root / f"{j:04d}.pt"
            if read(path.with_suffix(".json")) != [json_hash(protocol), file_hash(path)]:
                raise ValueError("Invalid transfer batch")
            batch = torch.load(path, weights_only=True, map_location="cpu")
            if list(batch["ids"]) != ids[j:j+10]:
                raise ValueError("Incorrect samples")
            for route, v in batch["views"].items():
                q = v["q"][:, -1:]
                pred = estimate(models, "predict", features(v["x"]), v["q"], 6101)[:, -1:]
                images = torch.cat([(v["z"]+up(field)/255).clamp(0, 1) for field in (-q, pred-q)])
                logits = net(images)
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite classifier output")
                predictions[route].append(logits.argmax(1).reshape(2, -1))
        for route, batches_ in predictions.items():
            zero, learned = torch.cat(batches_, 1).numpy()
            labels = np.array([int(archive[route, "residual"][s]["label"]) for s in ids])
            previous = np.array([int(archive[route, "residual"][s]["prediction"]) for s in ids])
            rec = contrast(stage, route, "zero", "residual", zero == labels, learned == labels)
            rec.update(previous_diff=int((previous != learned).sum()), residual_correct=int((learned == labels).sum()))
            records.append(rec)
            print(stage, route, rec["accuracy"], rec["delta_pp"])
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "reference_transfer.csv", records)


@torch.no_grad()
def run(out, dest):
    spec = read(out / "protocol.json")
    models = load_models(out, spec, "cpu")
    net, info = load_classifier(spec["classifier"]["path"], "cpu", spec["classifier"]["classes"])
    if info["sha256"] != spec["classifier"]["sha256"]:
        raise ValueError("Wrong classifier")
    archive = table(out, "test")
    mean = clean_data(out, spec, "train")[1][:, -1:].mean(0, keepdim=True)
    records = []
    groups = defaultdict(list)
    for j, batch in enumerate(batches(out, spec, "test")):
        clean = batch["views"]["clean"]
        for route, v in batch["views"].items():
            q = v["q"][:, -1:]
            pred = estimate(models, "predict", features(v["x"]), v["q"], 6101)[:, -1:]
            scale = rms(q-pred)/rms(q).clamp_min(1e-8)
            # Only paired_oracle uses the clean counterpart, solely for offline interpretation.
            fields = dict(residual=pred-q, zero=-q, mean=mean-q,
                          matched=-q*scale[:, None, None, None], paired_oracle=clean["q"][:, -1:]-q)
            outputs = torch.stack([(v["z"]+up(field)/255).clamp(0, 1) for field in fields.values()])
            logits = net(outputs.flatten(0, 1))
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite logits")
            preds = logits.argmax(1).view(len(fields), -1)
            edits = rms((outputs-v["z"]).flatten(0, 1)).view_as(preds)*255
            for k, method in enumerate(fields):
                for i, sid in enumerate(batch["ids"]):
                    row = dict(sample=sid, route=route, method=method, label=int(batch["labels"][i]),
                               prediction=int(preds[k,i]), edit=float(edits[k,i]))
                    records.append(row)
                    groups[route, method].append(row)
        if j % 50 == 0:
            print(j, flush=True)
    summary = []
    for route in ("clean", "pgd", "autoattack"):
        ids = spec["ids"]["test"]
        canonical = [int(archive[route, "residual"][sid]["prediction"]) for sid in ids]
        drift = sum(r["prediction"] != p for r, p in zip(groups[route, "residual"], canonical))
        print(route, "CPU vs GPU prediction differences", drift)
        scores = {m: np.array([r["prediction"] == r["label"] for r in groups[route, m]]) for m in fields}
        for method, hit in scores.items():
            values = groups[route, method]
            if [r["sample"] for r in values] != ids:
                raise ValueError("Wrong test order")
            rec = contrast("all", route, method, "residual", hit, scores["residual"])
            rec.update(edit=round(float(np.mean([r["edit"] for r in values])), 6), cpu_gpu_diff=drift)
            summary.append(rec)
            print(route, method, rec["accuracy"], rec["delta_pp"])
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "reference_summary.csv", summary)
    write(out / "reference.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    parser.add_argument("--transfer-mobile", help="Run the extension controls using this MobileNet checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.transfer_mobile:
        transfer(resolve_path(args.output), resolve_path(args.dest), args.transfer_mobile)
    else:
        run(resolve_path(args.output), resolve_path(args.dest))
