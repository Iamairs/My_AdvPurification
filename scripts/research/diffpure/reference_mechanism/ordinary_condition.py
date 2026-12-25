"""Apply the same q=100, t=180 input to the paired ordinary denoisers without retraining them."""
from statistics import mean, stdev
import time

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, reg, ro, save, sha, tr, valid, write_rows
import noise_training as nt
import plain
from sweep import BS, cohort


def prepare(model, process, state, mode):
    if mode == "direct":
        return model(state)
    a = state.new_tensor(float(process.alphas_cumprod[179])).view(1, 1, 1, 1)
    return model.clean(state, a)


def predict(model, process, net, mode, x, eps, device):
    aq = float(process.alphas_cumprod[99])
    at = float(process.alphas_cumprod[179])
    fields = []
    for j in range(0, len(x), BS):
        sl = slice(j, j+BS)
        image = x[sl].to(device)
        noise = eps[sl].to(device)
        t = torch.full((len(image),), 179, dtype=torch.long, device=device)
        state = process.q_sample(2*image-1, t, noise=noise*(at/aq*(1-aq)/(1-at))**.5)
        z = prepare(model, process, state, mode)
        fields.append(tr.responses(net, z)[0].cpu())
    return torch.cat(fields)


@torch.no_grad()
def main(device):
    spec = begin(device)
    prior = read(DOC/"noise_training.json")
    original = read(DOC/"plain.json")
    assert prior["source"] == json_hash(spec) and prior["script"] == sha(nt.__file__)
    assert prior["code"] == sha(nt.ablation.__file__) and prior["base"] == sha(nt.ablation.denoiser.__file__)
    assert original["script"] == sha(plain.__file__) and original["code"] == sha(plain.denoiser.__file__)
    assert device == prior["device"] == original["device"]
    meta = dict(parent=json_hash(prior), original=json_hash(original), q=100, t=180,
                network=sha(nt.ablation.__file__), script=sha(__file__), device=device)
    paths.write_once(DOC/"ordinary_condition.json", meta)
    teacher = fetch(spec, "train", "clean")
    net = paths.classifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    process = paths.purifier(spec, "cpu").process
    start, root = time.monotonic(), OUT/"ordinary_condition"
    inputs = {s: cohort(spec, s, device) for s in ("train", "test")}
    assert inputs["train"][0] == teacher["ids"]
    scores, detail = [], []
    for mode, seed in [("direct", original["seed"])]+[(m, s) for m in nt.MODES for s in nt.SEEDS]:
        if mode == "direct":
            path, identity = OUT/"plain/cnn_180/23.pt", [json_hash(original), 23]
            model = plain.denoiser.Denoiser()
        else:
            path, identity = nt.ROOT/f"{mode}_{seed}"/"23.pt", [json_hash(prior), mode, seed, 23]
            model = nt.ablation.NoiseEstimator()
        model.load_state_dict(load(path, identity)["model"])
        model.eval().to(device)
        data = {}
        for split, (ids, y, images, noise) in inputs.items():
            for route, v in images.items():
                target = root/f"{mode}_{seed}_{split}_{route}.pt"
                key = [json_hash(meta), mode, seed, split, route]
                if not valid(target, key):
                    pack = predict(model, process, net, mode, v, noise, device)
                    if not torch.isfinite(pack).all():
                        raise ValueError("Nonfinite response")
                    save(target, pack, key)
                data[split, route] = load(target, key)
        ids, y, views, _ = inputs["test"]
        for layers in ("123", "4", "1234"):
            fit = ro.SemanticReference(reg.select(data["train", "clean"], layers), teacher["deep"][:, 0])
            for rt in views:
                pred = fc(fit(reg.select(data["test", rt], layers))).argmax(1)
                desc = dict(mode=mode, seed=seed, route=rt, layers=layers)
                scores.append(dict(**desc, n=len(y), correct=int((pred == y).sum()),
                                   pct=round(100*float((pred == y).double().mean()), 4)))
                for sid, true, value in zip(ids, y.tolist(), pred.tolist()):
                    detail.append(dict(**desc, sample=sid, label=true, predicted=value))
        print(mode, seed, [r["pct"] for r in scores[-9:-6]], round(time.monotonic()-start, 1), flush=True)
    summary = []
    for m, route, k in dict.fromkeys((r["mode"], r["route"], r["layers"]) for r in scores):
        vals = [r["pct"] for r in scores if (r["mode"], r["route"], r["layers"]) == (m, route, k)]
        summary.append(dict(mode=m, route=route, layers=k, seeds=len(vals), n=2425, mean=round(mean(vals), 4),
                            sd=round(stdev(vals), 4) if len(vals) > 1 else ""))
    write_rows(DOC/"ordinary_condition.csv", summary)
    write_rows(DOC/"ordinary_condition_scores.csv", scores)
    write_rows(DOC/"ordinary_condition_items.csv", detail)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
