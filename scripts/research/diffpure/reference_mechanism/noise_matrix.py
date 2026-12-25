"""Disentangle injected input noise from the time supplied to the same pretrained denoiser."""
import sys
import time

import torch

from common import (DOC, OUT, begin, fetch, gpu_memory, json_hash, load, metric, paths,
                    read, read_csv, reg, ro, save, sha, tr, valid, write_rows)
from sweep import BS, cohort, extract, filters, results
from advpur.research.diffpure.reference_mechanism import ablation

GRID = [(q, t) for t in (100, 180, 260) for q in (0, 100, 180, 260)]
TEST = [p for p in GRID if 180 in p]
ROOT = OUT/"noise_matrix"


def key(meta, q, t, split):
    return ROOT/f"{q}_{t}_{split}.pt", [json_hash(meta), q, t, split]


def data(spec, meta, q, t, split):
    if q == t:
        return results(spec, f"dm_{t}", split)
    return load(*key(meta, q, t, split))


@torch.no_grad()
def main(device):
    start = time.monotonic()
    spec = begin(device)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    cpu = paths.classifier(spec, "cpu")
    train = fetch(spec, "train", "clean")
    levels = (20, 60, 100, 140, 180, 220, 260, 320, 400, 520, 700, 900)
    alpha = {str(t): float(pur.process.alphas_cumprod[t-1]) for t in levels}
    meta = dict(source=json_hash(spec), train=json_hash(train["ids"]), grid=[list(p) for p in GRID],
                test=[list(p) for p in TEST], device=device, torch=str(torch.__version__), batch=BS,
                script=sha(__file__), code=sha(ablation.__file__), filters=sha(filters.__file__),
                alpha=alpha, params=sum(p.numel() for p in pur.model.parameters()))
    paths.write_once(DOC/"noise_matrix.json", meta)
    strengths = []
    for t, a in alpha.items():
        strengths.append(dict(level=int(t), index=int(t)-1, alpha=a, snr=a/(1-a),
                              equivalent_sigma=127.5*((1-a)/a)**.5))
    write_rows(DOC/"strengths.csv", strengths)
    for split in ("train", "val", "test"):
        group = cohort(spec, split, device)
        x, eps = group[2]["clean"][:BS].to(device), group[3][:BS].to(device)
        for t in (100, 180, 260):
            reference = filters.transform(f"dm_{t}", pur, x, eps)
            control = ablation.estimate(pur.process, pur.noise_model, x, eps, t, t)
            torch.testing.assert_close(control, reference, rtol=0, atol=0)
        if split != "train":
            raw = results(spec, "raw", split)
            teacher = tr.blocks(raw["stats"]["clean"])[3][:, :512]
        rows, detail = [], []
        for q, t in (TEST if split == "test" else GRID):
            path, identity = key(meta, q, t, split)
            if q != t and not valid(path, identity):
                def fn(x, eps):
                    return ablation.estimate(pur.process, pur.noise_model, x, eps, q, t)
                obs = extract(net, pur, "control", group, device, fn=fn)
                save(path, obs, identity)
            if split != "train":
                obs = data(spec, meta, q, t, split)
                inp = data(spec, meta, q, t, "train")
                assert inp["ids"] == train["ids"] and obs["ids"] == group[0] == raw["ids"]
                fit = ro.SemanticReference(reg.select(inp["stats"]["clean"]), train["deep"][:, 0])
                clean = fit(reg.select(obs["stats"]["clean"]))
                for route, v in obs["stats"].items():
                    target = fit(reg.select(v))
                    direct = tr.blocks(v)[3][:, :512]
                    pred = cpu.backbone.fc(target).argmax(1)
                    base = cpu.backbone.fc(direct).argmax(1)
                    rows.append(dict(split=split, actual=q, condition=t, route=route,
                                     **metric(cpu.backbone.fc, target, obs["y"], teacher),
                                     bias=float((clean-teacher).square().mean()),
                                     drift=float((target-clean).square().mean()),
                                     direct=int((base == obs["y"]).sum()),
                                     rmse=float(obs["error"][route].mean()), paired=float(obs["drift"][route].mean())))
                    for i, sid in enumerate(obs["ids"]):
                        detail.append(dict(actual=q, condition=t, route=route, sample=sid, label=int(obs["y"][i]),
                                           joint=int(pred[i]), direct=int(base[i])))
            print(split, q, t, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        if rows:
            write_rows(DOC/f"noise_matrix_{split}.csv", rows)
            write_rows(DOC/f"noise_matrix_{split}_items.csv", detail)


if __name__ == "__main__":
    main(sys.argv[1])
