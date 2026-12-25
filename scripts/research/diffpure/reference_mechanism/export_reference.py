"""Export just the first-observation predictor; check all SOC predictions before saving locally."""
import argparse

import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, save, sha, valid
import condition_readout as fit
from noise_matrix import data as matrix
from advpur.research.diffpure.reference_mechanism import ablation, conditioned

OUTPUT = OUT/"inference"


def build(spec, mode, layers, seed=2501):
    previous = read(DOC/"condition_readout.json")
    source = read(DOC/"noise_matrix.json")
    assert previous["parent"] == json_hash(source) and previous["script"] == sha(fit.__file__)
    assert source["source"] == json_hash(spec) and source["code"] == sha(ablation.__file__)
    x = matrix(spec, source, 100, 180, "train")
    y = fetch(spec, "train", "clean")
    assert x["ids"] == y["ids"]
    stats, target = x["stats"]["clean"], y["deep"][:, 0]
    if mode == "krr":
        head = ro.SemanticReference(reg.select(stats, layers), target)
        return conditioned.KernelReadout(head, layers), "krr_"+layers
    if mode != "mlp" or seed not in previous["seeds"]:
        raise ValueError("Unknown estimator")
    raw = reg.flat(stats, layers)
    model = fit.study.emb.Regression(raw.shape[1]).eval()
    model.load_state_dict(load(*fit.fit_key(previous, 100, 180, layers, seed))["state"])
    offset = target.mean(0)
    head = conditioned.OrdinaryReadout(model.encoder, model.head, raw.mean(0), raw.std(0, unbiased=False),
                                       offset, (target-offset).square().mean().sqrt(), layers)
    return head, f"mlp_{layers}_{seed}"


def restore(spec, name):
    meta = read(DOC/f"export_{name}.json")
    if (meta["classifier"] != spec["classifier"]["sha256"] or meta["diffusion"] != spec["model"]["sha256"]
            or meta["code"] != sha(conditioned.__file__) or meta["ablation"] != sha(ablation.__file__)
            or meta["architecture"] != sha(fit.study.emb.__file__) or meta["reference"] != sha(ro.__file__)
            or meta["reader"] != name or meta["source"] != json_hash(spec) or meta["script"] != sha(__file__)):
        raise ValueError("Export does not match the pinned deployment")
    state = load(OUTPUT/(name+".pt"), json_hash(meta))
    layers = meta["layers"]
    if name.startswith("mlp_"):
        model = fit.study.emb.Regression(len(state["mean"]))
        head = conditioned.OrdinaryReadout(model.encoder, model.head, state["mean"], state["scale"],
                                            state["output_center"], state["output_scale"], layers)
        head.load_state_dict(state, strict=True)
    else:
        body = ro.SemanticReference.__new__(ro.SemanticReference)
        torch.nn.Module.__init__(body)
        body.count = len(layers)
        for key, v in state.items():
            body.register_buffer(key.removeprefix("kernel."), v)
        head = conditioned.KernelReadout(body, layers)
    return head.eval().requires_grad_(False)


def inference(spec, name, device):
    reader = restore(spec, name)
    net = paths.classifier(spec, device)
    pur = paths.purifier(spec, device)
    return conditioned.FirstObservation(pur, net, reader.to(device)).eval().requires_grad_(False)


@torch.no_grad()
def main(mode, layers, seed):
    spec = begin()
    head, name = build(spec, mode, layers, seed)
    head.eval()
    expected = {(r["sample"], r["route"]): int(r[name]) for r in read_csv(DOC/"condition_items.csv")
                if r["actual"] == "100" and r["condition"] == "180"}
    fc = paths.classifier(spec, "cpu").backbone.fc
    test = matrix(spec, read(DOC/"noise_matrix.json"), 100, 180, "test")
    meta = dict(reader=name, layers=layers, source=json_hash(spec), classifier=spec["classifier"]["sha256"],
                diffusion=spec["model"]["sha256"], actual=100, condition=180, n=len(expected),
                script=sha(__file__), code=sha(conditioned.__file__), ablation=sha(ablation.__file__),
                architecture=sha(fit.study.emb.__file__), reference=sha(ro.__file__),
                elements=sum(v.numel() for v in head.state_dict().values()))
    paths.write_once(DOC/f"export_{name}.json", meta)
    path, key = OUTPUT/(name+".pt"), json_hash(meta)
    if not valid(path, key):
        save(path, head.state_dict(), key)
    restored = restore(spec, name)
    for route, v in test["stats"].items():
        target = restored(v)
        torch.testing.assert_close(target, head(v), atol=0, rtol=0)
        pred = fc(target).argmax(1).tolist()
        assert pred == [expected[s, route] for s in test["ids"]]
    print(name, "verified", len(expected), "bytes", path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["mlp", "krr"], default="mlp")
    parser.add_argument("--layers", choices=["123", "4", "1234"], default="4")
    parser.add_argument("--seed", type=int, default=2501)
    main(**vars(parser.parse_args()))
