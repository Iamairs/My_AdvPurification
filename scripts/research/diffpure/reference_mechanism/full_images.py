"""Confirm B3, B5 and a fixed replacement for the B3 reference on all archived SOC images."""
import os
import sys
import time

import torch

from common import (DOC, OUT, ROUTES, atomic_json, begin, capture, fetch, gpu_memory, json_hash, load,
                    observations, paths, read, read_csv, ro, save, sha, tr, valid, write_rows)
from transfer import im, layer_guidance, readers, sched
from replicates import noise_like
import export_reference as ex
from advpur.research.diffpure.reference_mechanism import spectral as sp

ORIGINAL = {"late": "B3", "ramp": "B5"}
PLANS = {**ORIGINAL, "mlp": "B3"}
MODEL = "mlp_4_2501"
DEST = DOC/"full"
ROOT = OUT/"full"
BS = 10


def protocol(spec, device, transfer, ids):
    source = capture.DOC/"schedule"
    old = read(source/"B.json")
    assert old["module"] == sha(sched.__file__) and old["guidance"] == sha(layer_guidance.__file__)
    assert old["readout"] == sha(ro.__file__)
    assert all(old["levels"][code] == sched.weights(code) for code in PLANS.values())
    pilot = read(source/"A.json")["ids"]+read(source/"confirm/protocol.json")["ids"]
    assert pilot == ids[:200] and len(ids) == len(set(ids)) == 2425
    remain = [k for k in ids if k not in set(pilot+transfer["ids"])]
    assert len(remain) == 2025
    return dict(source=json_hash(spec), split=json_hash(ids), remain=json_hash(remain),
                pilot=json_hash(pilot), transfer=json_hash(transfer), n=len(ids), other=len(remain),
                script=sha(__file__), code=sha(sched.__file__), edit=sha(layer_guidance.__file__),
                metrics=sha(im.__file__), spectral=sha(sp.__file__), reference=sha(ro.__file__),
                previous=json_hash(old), plans=PLANS, levels={k: sched.weights(v) for k, v in PLANS.items()},
                deterministic=torch.are_deterministic_algorithms_enabled(), new_reference=read(DOC/f"export_{MODEL}.json"),
                inference=sha(ex.conditioned.__file__), workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                routes=dict(ROUTES), batch=BS, seed=772, device=device, torch=str(torch.__version__))


def historical():
    fixed = {(r["sample"], r["route"]): r for r in read_csv(capture.DOC/"fixed/test_images.csv")}
    earlier = {}
    for plan, code in ORIGINAL.items():
        for path in (capture.DOC/"schedule", capture.DOC/"schedule/confirm"):
            for r in read_csv(path/(code+".csv")):
                earlier[plan, r["sample"], r["route"]] = r
    return fixed, earlier


def measurement(net, mobile, mobile_features, image, base, clean, teacher, external, clean_branch):
    h = tr.responses(net, image)[1]
    other = mobile_features(image)
    rounded = (image*255).round()/255
    stats = dict(resnet=net.backbone.fc(h).argmax(1), mobile=mobile[1][-1](other).argmax(1),
                 png_resnet=net(rounded).argmax(1), png_mobile=mobile(rounded).argmax(1),
                 **im.measures(image, clean), cos_resnet=sp.cosine(h, teacher),
                 cos_mobile=sp.cosine(other, external), change=sp.size(image-base),
                 paired_rms=sp.size(image-clean_branch))
    if (image.min() < 0 or image.max() > 1 or not all(torch.isfinite(a).all() for a in stats.values())):
        raise ValueError("Invalid image measurement")
    return {k: v.tolist() for k, v in stats.items()}


@torch.no_grad()
def main(device, *requested):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .10)
    training = fetch(spec, "train", "clean")
    data, first = observations(spec, "test")
    net, mobile, transfer, _ = readers(spec, device)
    mobile_features = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    pur = paths.purifier(spec, device)
    reference = ro.FirstStepReference(training["stats"][:, 1], training["deep"][:, 0]).eval().to(device)
    new = ex.conditioned.FirstObservation(pur, net, ex.restore(spec, MODEL).to(device)).eval()
    expected = {(r["sample"], r["route"]): int(r[MODEL]) for r in read_csv(DOC/"condition_items.csv")
                if r["actual"] == "100" and r["condition"] == "180"}
    ids = data["ids"]
    meta = protocol(spec, device, transfer, ids)
    DEST.mkdir(parents=True, exist_ok=True)
    paths.write_once(DEST/"protocol.json", meta)
    identity = json_hash(meta)
    fixed, prior = historical()
    pilot = set(ids[:200]+transfer["ids"])
    noise = noise_like(data["raw"], device, meta["seed"])
    for name in (requested or PLANS):
        code = PLANS[name]
        output, start = [], time.monotonic()
        for j in range(0, len(ids), BS):
            path, key = ROOT/name/f"{j:04d}.pt", [identity, name, j]
            if not valid(path, key):
                sl = slice(j, j+BS)
                clean = data["raw"][sl].to(device)
                teacher = tr.responses(net, clean)[1]
                external = mobile_features(clean)
                eps = noise[sl].to(device)
                entries, images = [], {}
                for route, label in ROUTES.items():
                    x, z = data[label][sl].to(device), data[route][sl].to(device)
                    if name == "mlp":
                        target = new.reference(x, eps)
                        guided = ex.conditioned.guide_from_reference(pur, net, x, eps, target, code)
                    else:
                        guided, target, _ = sched.guided(pur, net, reference, x, eps, code)
                        check, _ = reference.from_stats(first[route][sl].to(device), net.backbone.fc)
                        torch.testing.assert_close(target, check, rtol=1e-5, atol=1e-5)
                    if j == 0 or j+BS >= len(ids):
                        base, _, _ = sched.guided(pur, net, reference, x, eps, "B0")
                        torch.testing.assert_close(z, base, atol=0, rtol=0)
                        repeat = (new.purify(x, eps, code) if name == "mlp" else
                                  ex.conditioned.guide_from_reference(pur, net, x, eps, target, code))
                        torch.testing.assert_close(guided, repeat, atol=0, rtol=0)
                        torch.testing.assert_close(mobile(guided), mobile[1][-1](mobile_features(guided)))
                    if route == "clean":
                        clean_guided, clean_z = guided, z
                    images[route] = guided.cpu()
                    fields = {name: measurement(net, mobile, mobile_features, guided, z, clean, teacher,
                                                external, clean_guided)}
                    if name == "late":
                        fields["ddim"] = measurement(net, mobile, mobile_features, z, z, clean, teacher, external, clean_z)
                    classes = net.backbone.fc(target).argmax(1).tolist()
                    for i, sid in enumerate(ids[sl]):
                        old = fixed[sid, route]
                        for method, measures in fields.items():
                            row = dict(sample=sid, route=route, method=method, label=int(data["y"][i+j]),
                                       outside=int(sid not in pilot), reference=classes[i],
                                       **{k: v[i] for k, v in measures.items()})
                            if row["label"] != int(old["label"]):
                                raise ValueError("New label")
                            if method == "ddim" and row["resnet"] != int(old["pred_ddim"]):
                                raise ValueError(f"Different DDIM prediction {sid}, {route}")
                            if method in ORIGINAL and j < 200:
                                item = prior[name, sid, route]
                                # The historical pilot used nondeterministic gradient kernels.
                                # Record every difference; compare new deterministic calls bit for bit above.
                                if (int(item["reference"]) != classes[i]
                                        or abs(float(item["rms"])-row["change"]) > .05):
                                    raise ValueError(f"Changed pilot {name} {sid} {route}")
                            entries.append(row)
                save(path, dict(rows=entries, images=images), key)
                if j % 200 == 0:
                    print(name, j+len(ids[sl]), round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
            output.extend(load(path, key)["rows"])
        rows = [r for r in output if r["method"] == name]
        assert len(rows) == 7275
        if name in ORIGINAL:
            audit = []
            for r in rows[:600]:
                old = prior[name, r["sample"], r["route"]]
                audit.append(dict(method=name, sample=r["sample"], route=r["route"], historical=int(old["pred"]),
                                  current=r["resnet"], delta_rms=r["change"]-float(old["rms"])))
            write_rows(DEST/f"{name}_replay.csv", audit)
        mismatches = sum(r["reference"] != (expected[r["sample"], r["route"]] if name == "mlp" else
                         int(fixed[r["sample"], r["route"]]["pred_joint"])) for r in rows)
        if mismatches > 1:
            raise ValueError(f"Unexpected reference differences {mismatches}")
        write_rows(DEST/f"{name}.csv", rows)
        if name == "late":
            write_rows(DEST/"ddim.csv", [r for r in output if r["method"] == "ddim"])
        perf = dict(protocol=identity, elapsed=round(time.monotonic()-start, 2),
                    reference_changes=mismatches, peak=gpu_memory(device))
        atomic_json(DEST/f"{name}.json", perf)
        print(name, perf, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
