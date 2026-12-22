"""Compare VP endpoint subtraction with distributed reverse drift on the same paths."""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch

from collect_transport_full import DEFAULT, atomic_json, file_hash, json_hash, read, resolve_path, response
from fit_transport_full import estimate, features
from report_transport_full import DOCS, contrast, table, write
from score_transport_full import rms, up
from transfer_transport_full import SDEPurifier, setup
from advpur.research.diffpure import transport_guidance as guidance


def correction(models, x, q):
    pred = estimate(models, "predict", features(x), q, 6101)
    return up((pred[:, -1:] - q[:, -1:]) / 255)


def check_gradient(pur, classifier, models, sde, x):
    """Differentiate two independent draws through all steps including the response."""
    grads = []
    for k in range(2):
        torch.manual_seed(8300+k)
        leaf = x.detach().requires_grad_(True)
        noise, probe = torch.randn_like(leaf), torch.randn_like(leaf)
        q = response(pur.noise_model, pur.process, leaf, probe)
        edit = correction(models, leaf, q)
        z = guidance.guided_vp(sde, leaf, edit, noise, 8400+k)
        logits = classifier(z)
        grad, field = torch.autograd.grad(logits.max(), (leaf, edit))
        for vec in (grad, field):
            if not torch.isfinite(vec).all() or vec.norm() == 0:
                raise ValueError("Degenerate gradient")
        grads.append(grad)
        with torch.no_grad():
            direct = guidance.guided_vp(sde, x, edit.detach(), noise, 8400+k)
            torch.testing.assert_close(direct, z.detach(), atol=1e-5, rtol=1e-5)
        gc.collect()
    return dict(input_norms=[g.norm().item() for g in grads],
                mean_grad_norm=torch.stack(grads).mean(0).norm().item())


class CheckpointModel(torch.nn.Module):
    def __init__(self, pur):
        super().__init__()
        self.pur = pur

    def forward(self, x, t, **kwargs):
        return self.pur.noise_model(x, t, **kwargs)


def main(out, dest, device, gradient):
    spec, ds, indices, pur, clf, models = setup(out, device)
    vp = read(out / "vp/protocol.json")
    if (vp["source"] != json_hash(spec) or vp["models"] != read(out / "models/training.json")
            or vp["ids"] != [ds.records[i]["output"] for i in indices]
            or read(out / "vp.json")["protocol"] != json_hash(vp)):
        raise ValueError("Different conditions for VP reference")
    sde = SDEPurifier(CheckpointModel(pur), pur.model_config, vp["sampling"]).eval()
    folder = out / "guided"
    folder.mkdir(exist_ok=True)
    protocol = dict(reference=json_hash(vp), code=file_hash(Path(__file__)),
                    drift=file_hash(Path(guidance.__file__)), gain=1, index=179)
    if gradient:
        x = ds[indices[0]][0].unsqueeze(0).to(device)
        check = check_gradient(pur, clf, models, sde, x)
        check.update(sample=vp["ids"][0], protocol=protocol,
                     peak_mib=torch.cuda.max_memory_reserved(device)/2**20)
        print(check)
        atomic_json(folder / "gradient.json", check)
        return
    baseline = table(out, "vp")
    start = time.monotonic()
    rows = []
    with torch.no_grad():
        for j in range(0, len(indices), 10):
            path = out / "vp" / f"{j:04d}.pt"
            if read(path.with_suffix(".json")) != [json_hash(vp), file_hash(path)]:
                raise ValueError("VP cache changed")
            batch = torch.load(path, weights_only=True, map_location="cpu")
            if list(batch["ids"]) != vp["ids"][j:j+10]:
                raise ValueError("Wrong VP batch")
            result = folder / f"{j:04d}.json"
            if result.exists() and read(result)["protocol"] == protocol:
                rows.extend(read(result)["rows"])
                continue
            images = batch["views"]["clean"]["x"].to(device)
            noise = torch.randn(images.shape, device=device,
                                generator=torch.Generator(device=device).manual_seed(vp["noise"]+100*j))
            entropy = vp["brownian_start"]+100*j
            block = []
            for route, view in batch["views"].items():
                x, q, z = [view[k].to(device) for k in ("x", "q", "z")]
                if j == 0:
                    ref = guidance.guided_vp(sde, x, torch.zeros_like(x), noise, entropy)
                    torch.testing.assert_close(ref, z, rtol=1e-6, atol=1e-6)
                    gc.collect()
                edit = correction(models, x, q)
                guided = guidance.guided_vp(sde, x, edit, noise, entropy)
                gc.collect()
                logits = clf(guided)
                if not torch.isfinite(logits).all():
                    raise ValueError("Invalid guided logits")
                pred = logits.argmax(1).tolist()
                change = (rms(guided-z)*255).tolist()
                error = (rms(guided-images)*255).tolist()
                for i, sid in enumerate(batch["ids"]):
                    block.append(dict(sample=sid, route=route, label=int(batch["labels"][i]),
                                 vp=int(baseline[route, "ddim"][sid]["prediction"]),
                                 residual=int(baseline[route, "residual"][sid]["prediction"]),
                                 guided=pred[i], edit=change[i], error=error[i]))
            rows.extend(block)
            atomic_json(result, dict(protocol=protocol, rows=block))
            print(j+10, round(time.monotonic()-start, 1), torch.cuda.max_memory_reserved(device)/2**20)
    comparisons = []
    for route in ("clean", "res8_pgd", "res8_autoattack"):
        subset = [r for r in rows if r["route"] == route]
        if [r["sample"] for r in subset] != vp["ids"]:
            raise ValueError("Incomplete paired VP results")
        scores = {key: np.array([r[key] == r["label"] for r in subset]) for key in ("guided", "vp", "residual")}
        for ref in ("vp", "residual"):
            comp = contrast("vp", route, "guided", ref, scores["guided"], scores[ref])
            comp.update({k: round(np.mean([r[k] for r in subset]), 6) for k in ("edit", "error")})
            comparisons.append(comp)
            print(comp)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "guided.csv", rows)
    write(dest / "guided_summary.csv", comparisons)
    atomic_json(folder / "complete.json", dict(protocol=protocol, seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    parser.add_argument("--gradient", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.cuda.set_device(args.device)
    torch.cuda.set_per_process_memory_fraction(.05, args.device)
    main(resolve_path(args.output), resolve_path(args.dest), args.device, args.gradient)
