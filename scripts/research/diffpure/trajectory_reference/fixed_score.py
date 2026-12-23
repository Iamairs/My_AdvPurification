"""Paired fixed-input readouts and actual edits, with no test-time tuning."""
from pathlib import Path
import sys
import time

import torch

from capture import (atomic_json, fetch, file_hash, gpu_memory, init, json_hash, paths,
                     read, source, tr, write_rows)
from fixed_first import DEST, ROOT, ROUTES, observations, readout
from advpur.research.diffpure import layer_guidance

BATCH = 32


def fit(train):
    target = train["deep"][:, 0]
    first = train["stats"][:, 1]
    ref = readout.FirstStepReference(first, target)
    fourth = readout.SemanticReference([tr.blocks(first)[3][:, None]], target)
    raw = readout.SemanticReference(ref.inputs(train["stats"][:, 0]), target)
    return ref, fourth, raw


def predict(net, models, first, x, z):
    fc = net.backbone.fc
    ref, fourth, raw = models
    stats, initial = tr.responses(net, x)
    target, radius = ref.from_stats(first, fc)
    end = tr.responses(net, z)[1]
    edited = layer_guidance.refine(net, z, target, torch.ones_like(radius))
    diff = edited-z
    if diff.abs().max() > 6/255+2e-6 or edited.min() < 0 or edited.max() > 1:
        raise ValueError("Invalid change relative to paired DDIM image")
    after = tr.responses(net, edited)[1]
    accept = radius > 0
    gated = torch.where(accept[:, None], after, end)
    first_blocks = tr.blocks(first)
    # Layer 4 statistics start with the mean over spatial positions (original GAP).
    features = dict(raw=initial, raw_joint=raw(ref.inputs(stats)),
                    first=first_blocks[3][:, :512], ddim=end)
    for i, head in enumerate(ref.separate):
        features[f"layer{i+1}"] = head([first_blocks[i][:, None]])
    features.update(layer4=fourth([first_blocks[3][:, None]]),
                    joint=target, edited=after, gated=gated)
    if not torch.isfinite(radius).all() or not torch.isfinite(torch.stack(list(features.values()))).all():
        raise ValueError("Nonfinite features")
    return features, radius, edited


def summarize(route, records, scores, comparisons, audit):
    vals = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    y = vals["label"]
    hits = {k[5:]: v == y for k, v in vals.items() if k.startswith("pred_")}
    ok = vals["radius"] > 0
    for name, right in hits.items():
        scores.append(dict(route=route, method=name, n=len(y), correct=int(right.sum()),
                           pct=round(100*int(right.sum())/len(y), 4),
                           mse=float(vals["mse_"+name].mean())))
        for ref in ("ddim", "joint", "raw", "layer1"):
            base = hits[ref]
            won, lost = int((right & ~base).sum()), int((~right & base).sum())
            comparisons.append(dict(route=route, method=name, reference=ref, gain=won,
                                    loss=lost, net=won-lost, both_wrong=int((~right & ~base).sum())))
    for key, mask in (("all", torch.ones_like(ok)), ("agreed", ok), ("disagreed", ~ok)):
        a, b, e = (hits[k] for k in ("ddim", "joint", "edited"))
        audit.append(dict(route=route, subset=key, n=int(mask.sum()),
                          reference_wrong=int((mask & ~b).sum()),
                          end_wrong_ref_right=int((mask & ~a & b).sum()),
                          edited_rescue=int((mask & ~a & b & e).sum()),
                          end_right_ref_wrong=int((mask & a & ~b).sum()),
                          edited_loss=int((mask & a & ~b & ~e).sum()),
                          changed=int((mask & (vals["delta"] > 0)).sum()),
                          avg_edit_rms=float(vals["delta"][mask].mean()),
                          max_edit=float(vals["peak"][mask].max()) if mask.any() else None,
                          end_rmse=float(vals["end_rmse"][mask].mean()),
                          edit_rmse=float(vals["edit_rmse"][mask].mean())))
    print(route, {k: int(v.sum()) for k, v in hits.items()}, flush=True)
    return vals


def rms(x):
    return x.flatten(1).square().mean(1).sqrt()*255


@torch.no_grad()
def main(device):
    init(device, .075)
    spec = source()
    net = paths.classifier(spec, device).eval()
    train = fetch(spec, "train", "clean")
    models = [m.to(device).eval() for m in fit(train)]
    for stage in ("test", "repeat"):
        start = time.monotonic()
        data, first = observations(spec, stage)
        if set(data["ids"]) & set(train["ids"]):
            raise ValueError("Training and test overlap")
        scores, comparisons, audit, images = [], [], [], []
        for route, key in ROUTES.items():
            records = []
            for j in range(0, len(data["ids"]), BATCH):
                sl = slice(j, j+BATCH)
                x, z, clean = [data[k][sl].to(device) for k in (key, route, "raw")]
                features, radius, edit = predict(net, models, first[route][sl].to(device), x, z)
                # The clean target is only observed for offline diagnostics.
                teacher = features["raw"] if route == "clean" else tr.responses(net, clean)[1]
                row = dict(label=data["y"][sl], radius=radius, delta=rms(edit-z),
                           peak=(edit-z).abs().flatten(1).amax(1)*255,
                           end_rmse=rms(z-clean), edit_rmse=rms(edit-clean))
                for name, h in features.items():
                    row["pred_"+name] = net.backbone.fc(h).argmax(1)
                    row["mse_"+name] = (h-teacher).square().mean(1)
                records.append({k: v.cpu() for k, v in row.items()})
            vals = summarize(route, records, scores, comparisons, audit)
            images.extend(dict(route=route, sample=sample, **{k: v[i].item() for k, v in vals.items()
                              if not k.startswith("mse_")}) for i, sample in enumerate(data["ids"]))
        for key, rows in (("summary", scores), ("paired", comparisons), ("images", images), ("audit", audit)):
            write_rows(DEST/f"{stage}_{key}.csv", rows)
        atomic_json(DEST/f"{stage}_score.json", dict(
            seconds=round(time.monotonic()-start, 2), peak_mib=gpu_memory(device),
            device=device, torch=str(torch.__version__), batch=BATCH, script=file_hash(Path(__file__)),
            training=json_hash(read(ROOT.parent/"train"/"protocol.json")),
            first=json_hash(read(ROOT/stage/"complete.json")["protocol"]),
            guidance=file_hash(Path(layer_guidance.__file__)), steps=4, max_step_levels=1.5,
            gate="radius > 0", ridge=0.1))


if __name__ == "__main__":
    main(sys.argv[1])
