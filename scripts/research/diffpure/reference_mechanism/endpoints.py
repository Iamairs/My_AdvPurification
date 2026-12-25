"""Paired first- and last-step calibration on full SOC using the original DDIM endpoints."""
import torch

from common import (DOC, OUT, begin, capture, json_hash, load, observations, paths, read,
                    read_csv, reg, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
from sweep import results
from transfer import heads, im


@torch.no_grad()
def main():
    spec = begin()
    net = paths.classifier(spec, "cpu")
    fc = net.backbone.fc
    models = heads(spec, "cpu")
    first, last = models[0], models[-1]
    batch, initial = observations(spec, "test")
    ids, y = batch["ids"], batch["y"]
    ix = draws(y)
    old = {(r["sample"], r["route"]): r for r in read_csv(capture.DOC/"fixed/test_images.csv")}
    raw = results(spec, "raw", "test")
    assert raw["ids"] == ids and len(ids) == 2425 and torch.equal(raw["y"], y)
    truth = tr.blocks(raw["stats"]["clean"])[3][:, :512]
    meta = dict(data=json_hash(spec), time=json_hash(read(DOC/"time_heads.json")),
                fixed=json_hash(read(capture.DOC/"fixed/test_first.json")), script=sha(__file__),
                metrics=sha(im.__file__), device="cpu", batch=24, torch=str(torch.__version__))
    paths.write_once(DOC/"endpoints.json", meta)
    rows, items, metrics, clean = [], [], [], {}
    for route in ("clean", "pgd", "aa"):
        path = OUT/"endpoints"/(route+".pt")
        key = [json_hash(meta), route]
        if not valid(path, key):
            desc, fidelity = [], []
            for j in range(0, len(y), 24):
                sl = slice(j, j+24)
                z = batch[route][sl]
                desc.append(tr.responses(net, z)[0])
                fidelity.append(im.measures(z, batch["raw"][sl]))
            save(path, dict(stats=torch.cat(desc), **{k: torch.cat([d[k] for d in fidelity]) for k in fidelity[0]}), key)
        data = load(path, key)
        f0, f1 = reg.select(initial[route]), reg.select(data["stats"])
        encoded = dict(first=first(f0), last=last(f1), first_on_last=first(f1),
                       first_fc=tr.blocks(initial[route])[3][:, :512], last_fc=tr.blocks(data["stats"])[3][:, :512])
        if route == "clean":
            clean = encoded
        pred = {k: fc(v).argmax(1) for k, v in encoded.items()}
        for name, field in (("first", "pred_joint"), ("first_fc", "pred_first"), ("last_fc", "pred_ddim")):
            prior = torch.tensor([int(old[sid, route][field]) for sid in ids])
            mismatch = int((pred[name] != prior).sum())
            print(route, name, "different from GPU", mismatch, flush=True)
            if mismatch > 1:
                raise ValueError(f"Different readout {name}")
        for name, h in encoded.items():
            right = pred[name] == y
            bias, delta = clean[name]-truth, h-clean[name]
            rows.append(dict(route=route, method=name, correct=int(right.sum()),
                             pct=round(100*float(right.double().mean()), 4),
                             bias=float(bias.square().mean()), drift=float(delta.square().mean()),
                             total=float((h-truth).square().mean()),
                             **paired(right.numpy(), (pred["first"] == y).numpy(), ix)))
        to_clean = (batch[route]-batch["clean"]).flatten(1).square().mean(1).sqrt()*255
        metrics.append(dict(route=route, n=len(y), paired_rms=float(to_clean.mean()),
                            **{k: float(v.mean()) for k, v in data.items() if k != "stats"}))
        for i, sid in enumerate(ids):
            items.append(dict(sample=sid, route=route, label=int(y[i]), paired_rms=round(float(to_clean[i]), 6),
                              **{k: int(v[i]) for k, v in pred.items()},
                              **{k: round(float(v[i]), 6) for k, v in data.items() if k != "stats"}))
        print(route, [r["correct"] for r in rows[-len(pred):]], flush=True)
    write_rows(DOC/"endpoints.csv", rows)
    write_rows(DOC/"endpoints_images.csv", metrics)
    write_rows(DOC/"endpoints_items.csv", items)


if __name__ == "__main__":
    main()
