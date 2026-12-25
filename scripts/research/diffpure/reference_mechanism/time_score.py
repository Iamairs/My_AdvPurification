"""Calibrate each time step separately, and test the original fixed regressor without recalibration."""
import torch

from common import (DOC, OUT, atomic_json, begin, fetch, json_hash, metric, paths, reg,
                    ro, save, sha, tr, write_rows)
from time_series import PROBE, STEPS, retrieve


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    dev = retrieve(spec, "train")
    val = retrieve(spec, "val")
    training = fetch(spec, "train", "clean")
    valid = fetch(spec, "val", "clean")
    assert dev["ids"] == training["ids"] and val["ids"] == valid["ids"]
    y = val["y"]
    deep, truth = training["deep"][:, 0], valid["deep"][:, 0]
    info = val["paired"]
    rows, trace, prediction, estimates = [], [], {}, []
    initial = ro.SemanticReference(reg.select(training["stats"][:, 1]), deep)
    heads = []
    for i, t in enumerate(STEPS):
        step = dict(step=i+1, t=t)
        model = ro.SemanticReference(reg.select(dev["clean"][:, i]), deep)
        heads.append(model.state_dict())
        features = {}
        for route in ("clean", "pgd"):
            stats = val[route][:, i]
            features[route] = dict(time=model(reg.select(stats)), first=initial(reg.select(stats)),
                                   direct=tr.blocks(stats)[3][:, :512])
        for method in features["clean"]:
            clean = features["clean"][method]
            est = features["pgd"][method]
            signal = est-clean
            bias = clean-truth
            correct_clean = fc(clean).argmax(1) == y
            correct = fc(est).argmax(1) == y
            if i == 0:
                prediction[method] = correct
            rows.append(dict(**step, readout=method, clean_correct=int(correct_clean.sum()),
                             pgd_correct=int(correct.sum()), n=len(y),
                             clean_error=float(bias.square().mean()), drift=float(signal.square().mean()),
                             cross=float(2*(bias*signal).mean()), total=float((est-truth).square().mean()),
                             worse_than_first=int((prediction[method] & ~correct).sum()),
                             better_than_first=int((~prediction[method] & correct).sum())))
        trace.append(dict(**step, n=len(y), **{k: float(v[:, i].mean()) for k, v in info.items()
                          if k != "restart"},
                          restart_rms=float(info["restart"][:, PROBE.index(i)].mean()) if i in PROBE else ""))
        estimates.append(fc(features["pgd"]["time"]).argmax(1))
    item = [dict(sample=sid, label=int(y[j]), pred="".join(str(int(v[j])) for v in estimates),
                 first_rms=float(info["image_rms"][j, 0]), last_rms=float(info["image_rms"][j, -1]),
                 first_cos=float(info["input_cos"][j, 0]), last_cos=float(info["input_cos"][j, -1]))
            for j, sid in enumerate(val["ids"])]
    write_rows(DOC/"time_heads.csv", rows)
    write_rows(DOC/"time_state.csv", trace)
    write_rows(DOC/"time_items.csv", item)
    meta = dict(train=json_hash(dev["ids"]), source=json_hash(spec), time=STEPS, script=sha(__file__),
                reg=sha(reg.__file__), readout=sha(ro.__file__))
    save(OUT/"time_heads.pt", heads, json_hash(meta))
    atomic_json(DOC/"time_heads.json", meta)
    print("20 clean-only readouts fitted", [r["pgd_correct"] for r in rows if r["readout"] == "time"])


if __name__ == "__main__":
    main()
