"""Evaluate the same fixed first-step feature guidance at different DDIM steps."""
from pathlib import Path
import sys

import torch

from capture import fetch, file_hash, json_hash, paths, read
from fixed_first import ROUTES, readout
from schedule_a import BS, DEST, batch_rows, prepare, run_plan
from advpur.research.diffpure import layer_guidance, trajectory_schedule as guide

PLANS = [f"B{i}" for i in range(7)]


@torch.no_grad()
def main(device):
    spec, data, first, keys, net, pur, noise = prepare(device)
    train = fetch(spec, "train", "clean")
    if set(keys).intersection(train["ids"]):
        raise ValueError("Training overlap")
    reference = readout.FirstStepReference(train["stats"][:, 1], train["deep"][:, 0]).eval().to(device)
    a = read(DEST/"A.json")
    if a["ids"] != keys or a["source"] != json_hash(spec) or a["batch"] != BS:
        raise ValueError("A and B use different inputs")
    meta = dict(parent=json_hash(a), device=device, torch=str(torch.__version__),
                script=file_hash(Path(__file__)), module=file_hash(Path(guide.__file__)),
                guidance=file_hash(Path(layer_guidance.__file__)), readout=file_hash(Path(readout.__file__)),
                levels={k: guide.weights(k) for k in PLANS}, endpoint_B1=[1.5]*4,
                gain_B6="clamp(min_cross_layer_margin / max(joint_margin, 1e-8), 0, 1)")
    paths.write_once(DEST/"B.json", meta)
    for name in PLANS:
        def execute(sl, j):
            rows = []
            for route, key in ROUTES.items():
                x, base = data[key][sl].to(device), data[route][sl].to(device)
                z, target, gain = guide.guided(pur, net, reference, x, noise[sl], name)
                cached, _ = reference.from_stats(first[route][sl].to(device), net.backbone.fc)
                torch.testing.assert_close(target, cached, rtol=1e-5, atol=1e-5)
                if name == "B0":
                    torch.testing.assert_close(z, base, atol=0, rtol=0)
                if name == "B1" and (z-base).abs().max() > 6/255+2e-6:
                    raise ValueError("Exceeded endpoint budget")
                batch = batch_rows(name, route, data, sl, net, z, base)
                for row, cls, weight in zip(batch, net.backbone.fc(target).argmax(1).tolist(), gain.tolist()):
                    row.update(reference=cls, gain=weight)
                rows.extend(batch)
            return rows

        run_plan(name, json_hash(meta), execute, device)


if __name__ == "__main__":
    main(sys.argv[1])
