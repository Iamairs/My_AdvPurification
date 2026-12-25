"""Cross-serial transfer of frozen first-step predictors. No query metadata enters the model."""
import sys
import time

import torch

from common import (DOC, OUT, atomic_json, begin, fetch, gpu_memory, json_hash, load, paths,
                    read, reg, ro, save, sha, tr, valid, write_rows)
from cross_vehicle import get_vv
from sweep import filters, results
from advpur.research.diffpure.reference_mechanism import embedding as emb

BS = 12


@torch.no_grad()
def main(device):
    spec = begin(device)
    data, records = get_vv(spec)
    train = fetch(spec, "train", "clean")
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    seed = 420260
    views = {"clean": data["raw"], "pgd": data["raw_pgd"]}
    prior = read(DOC/"embedding.json")
    mlp = []
    for s in prior["seeds"]:
        model = emb.Regression(896)
        ck = load(OUT/"embedding"/f"mlp_{s}.pt", [json_hash(prior), "mlp", s])
        model.load_state_dict(ck["state"])
        mlp.append(model.eval())
    teacher = train["deep"][:, 0]
    center = teacher.mean(0)
    scale = (teacher-center).square().mean().sqrt()
    fc = paths.classifier(spec, "cpu").backbone.fc
    rows, detail = [], []
    start = time.monotonic()
    keys = [r["name"] for r in records]
    meta = dict(data=json_hash(read(paths.OUT/"vv/protocol.json")), source=json_hash(spec), bs=BS, seed=seed,
                ids=json_hash(data["ids"]), architecture=sha(emb.__file__), code=sha(__file__), device=device,
                stages=[180, 220], teacher=json_hash(prior))
    paths.write_once(DOC/"vehicle.json", meta)
    groups = {v: torch.tensor([name == v for name in keys]) for v in set(keys)}
    assert sorted(int(g.sum()) for g in groups.values()) == [857, 2712]
    for level in meta["stages"]:
        dev = results(spec, f"dm_{level}", "train")
        assert dev["ids"] == train["ids"]
        source = dev["stats"]["clean"]
        joint = ro.SemanticReference(reg.select(source), teacher)
        deep = ro.SemanticReference(reg.select(source, "4"), teacher)
        for route, batch in views.items():
            cache = OUT/"vehicle"/f"{level}_{route}.pt"
            identity = [json_hash(meta), level, route]
            if not valid(cache, identity):
                chunks, raw = [], []
                for j in range(0, len(batch), BS):
                    x = batch[j:j+BS].to(device)
                    eps = torch.randn(x.shape, device=device, generator=torch.Generator(device=device).manual_seed(seed+j))
                    first = filters.transform(f"dm_{level}", pur, x, eps)
                    chunks.append(tr.responses(net, first)[0].cpu())
                    raw.append(net(x).argmax(1).cpu())
                save(cache, dict(stats=torch.cat(chunks), raw=torch.cat(raw)), identity)
            pack = load(cache, identity)
            stats = pack["stats"]
            enc = joint.encode(reg.select(stats))
            sim = enc @ joint.anchors.T
            score, nn = sim.max(1)
            pred = dict(raw=pack["raw"], joint=fc(joint(reg.select(stats))).argmax(1),
                        layer4=fc(deep(reg.select(stats, "4"))).argmax(1), nearest=fc(teacher[nn]).argmax(1))
            if level == 180:
                q = emb.standardize(reg.flat(train["stats"][:, 1]), reg.flat(stats))
                for i, model in enumerate(mlp):
                    pred[f"mlp_{i}"] = fc(model(q)*scale+center).argmax(1)
            for name, mask in sorted(groups.items()):
                for method, classes in pred.items():
                    hit = classes[mask] == data["y"][mask]
                    rows.append(dict(level=level, route=route, name=name, method=method, n=len(hit),
                                     correct=int(hit.sum()), pct=round(100*float(hit.double().mean()), 4),
                                     similarity=float(score[mask].mean())))
            for i, sid in enumerate(data["ids"]):
                detail.append(dict(level=level, route=route, sample=sid, name=keys[i], serial=records[i]["serial"],
                                   label=int(data["y"][i]), similarity=round(float(score[i]), 6),
                                   **{k: int(v[i]) for k, v in pred.items()},
                                   **({} if level == 180 else {f"mlp_{j}": "" for j in range(3)})))
            print(level, route, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
    write_rows(DOC/"vehicle.csv", rows)
    write_rows(DOC/"vehicle_items.csv", detail)


if __name__ == "__main__":
    main(sys.argv[1])
