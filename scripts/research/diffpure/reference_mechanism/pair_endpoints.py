"""One fixed DDIM endpoint, one or two observations for the same ten local updates."""
import os
import sys
import time

import torch

from common import (DOC, OUT, begin, evaluation, gpu_memory, json_hash, load, paths, read,
                    read_csv, save, sha, tr, valid, write_rows)
from advpur.research.diffpure.reference_mechanism import fixed_correction as correction, spectral
import local_full as run
from replicates import noise_like

ROOT = OUT/"pair_endpoints"
DEST = DOC/"pair_endpoints"
MODES = ("single", "mean2", "pair2")


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .12)
    net, mobile, transfer, _ = run.fi.readers(spec, device)
    other = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    pur = paths.purifier(spec, device)
    predictor = run.fi.ex.conditioned.FirstObservation(pur, net, run.fi.ex.restore(spec, run.fi.MODEL).to(device)).eval()
    data = evaluation(spec)
    ids, y, views, field = run.sw.cases(spec, run.sw.cohort(spec, "test", device), transfer)
    local = read(run.DEST/"protocol.json")
    assert local == run.protocol(spec, device, transfer, ids) and ids == data["ids"]
    pairs = read(DOC/"condition_pairs.json")
    assert pairs["seeds"][0] == local["noise_seed"]
    independent = noise_like(data["raw"], device, pairs["seeds"][1])
    info = dict(local=json_hash(local), source=json_hash(pairs), script=sha(__file__), code=sha(correction.__file__),
                batch=local["batch"], device=device, torch=str(torch.__version__), methods=list(MODES),
                nfe=dict(single=21, mean2=22, pair2=22), deterministic=True, steps=10, strength=.6,
                seeds=pairs["seeds"][:2], split=local["split"], outside=local["outside"])
    DEST.mkdir(parents=True, exist_ok=True)
    paths.write_once(DEST/"protocol.json", info)
    identity = json_hash(info)
    previous = {(r["sample"], r["route"]): r for r in read_csv(run.DEST/"items.csv") if r["method"] == "end_06"}
    direct = {(r["sample"], r["route"]): r for r in read_csv(DOC/"condition_pairs_items.csv")
              if r["reader"] == run.fi.MODEL}
    start, output = time.monotonic(), []
    for j in range(0, len(ids), info["batch"]):
        path, key = ROOT/f"{j:04d}.pt", [identity, j]
        sl = slice(j, j+info["batch"])
        if not valid(path, key):
            clean, eps, extra = [v[sl].to(device) for v in (views["clean"], field, independent)]
            teacher, external = tr.responses(net, clean)[1], other(clean)
            stored = load(run.ROOT/f"{j:04d}.pt", [info["local"], j])["images"]
            bundle, entries, clean_branch = {}, [], {}
            for route in run.ROUTES:
                mapped = run.sw.MAP.get(route)
                x = views[route][sl].to(device)
                base = (stored[route]["ddim"] if mapped is None else data[mapped][sl]).to(device)
                target = predictor.reference(x, eps)
                for mode, second in (("single", None), ("mean2", extra), ("pair2", -eps)):
                    vector = target if second is None else (target+predictor.reference(x, second))*.5
                    score = net.backbone.fc(vector).argmax(1)
                    if mode == "single":
                        image = stored[route]["end_06"].to(device)
                    else:
                        image = run.fi.layer_guidance.refine(net, base, vector, x.new_ones(len(x)), steps=10, strength=.6)
                        bundle[route, mode] = image.cpu()
                    if route == "clean":
                        clean_branch[mode] = image
                    if j == 0 or j+info["batch"] >= len(ids):
                        calls = []
                        hook = pur.model.register_forward_hook(lambda *args: calls.append(1))
                        try:
                            replay = correction.correct_image(predictor, x, eps, source="endpoint", second_noise=second)
                        finally:
                            hook.remove()
                        assert len(calls) == info["nfe"][mode]
                        torch.testing.assert_close(replay, image, atol=0, rtol=0)
                        if mode == "single":
                            raw = correction.correct_image(predictor, x, eps, source="input")
                            torch.testing.assert_close(raw.cpu(), stored[route]["raw_15"], atol=0, rtol=0)
                    fields = run.fi.measurement(net, mobile, other, image, base, clean, teacher, external, clean_branch[mode])
                    fields["input_change"] = spectral.size(image-x).tolist()
                    for i, sid in enumerate(ids[sl]):
                        old = previous[sid, route]
                        row = dict(sample=sid, label=int(y[i+j]), route=route, method=mode, reference=int(score[i]),
                                   outside=int(old["outside"]), **{k: v[i] for k, v in fields.items()})
                        if mode == "single" and any(row[k] != int(old[k]) for k in ("label", "reference", "resnet",
                                                                                      "mobile", "png_resnet", "png_mobile")):
                            raise ValueError(f"Different single baseline at {sid}, {route}")
                        row["prior_disagreement"] = int(row["reference"] != int(direct[sid, mapped][mode])) if mapped else 0
                        entries.append(row)
            save(path, dict(rows=entries, images=bundle), key)
            if j % 200 == 0:
                print(j, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        output.extend(load(path, key)["rows"])
    changes = sum(r["prior_disagreement"] for r in output)
    if changes > 3 or len(output) != 2425*5*3:
        raise ValueError(f"Recheck prior classifications ({changes}) or sample count ({len(output)})")
    write_rows(DEST/"items.csv", output)
    print("verified", len(output), "rows", changes, "reference differences", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
