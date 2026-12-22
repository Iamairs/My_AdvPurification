"""Separate class-shared spatial information from individual-image guidance."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from collect_transport_full import DEFAULT, load_classifier, read, resolve_path
from fit_transport_full import batches, estimate, features, load_models
from report_transport_full import DOCS, contrast, table, write
from score_transport_full import up


def permutations(labels):
    rng = np.random.default_rng(7049)
    groups = [rng.permutation(np.flatnonzero(labels == k)) for k in sorted(set(labels))]
    same = np.empty_like(labels)
    for g in groups:
        same[g] = np.roll(g, 1)
    order = np.concatenate(groups)
    other = np.empty_like(labels)
    other[order] = np.roll(order, max(map(len, groups)))
    for name, p in (("within", same), ("across", other)):
        if (sorted(p) != list(range(len(labels))) or (p == np.arange(len(labels))).any()
                or not ((labels[p] == labels) == (name == "within")).all()):
            raise ValueError("Invalid permutation")
    return {"within": same, "across": other}


@torch.no_grad()
def run(out, dest):
    spec = read(out / "protocol.json")
    ids = spec["ids"]["test"]
    data = table(out, "test")
    labels = np.array([int(data["clean", "ddim"][s]["label"]) for s in ids])
    perms = permutations(labels)
    models = load_models(out, spec, "cpu")
    net, info = load_classifier(spec["classifier"]["path"], "cpu", spec["classifier"]["classes"])
    if info["sha256"] != spec["classifier"]["sha256"]:
        raise ValueError("Wrong classifier")
    fields = defaultdict(list)
    for b in batches(out, spec, "test"):
        for route, view in b["views"].items():
            f, q = features(view["x"]), view["q"]
            fields[route, "full"].append(estimate(models, "full", f, q))
            pred = estimate(models, "predict", f, q, 6101)
            fields[route, "residual"].append((pred[:, -1:]-q[:, -1:])/255)
    fields = {key: torch.cat(parts) for key, parts in fields.items()}
    scores = defaultdict(list)
    saved = []
    for j, b in enumerate(batches(out, spec, "test")):
        idx = np.arange(j*10, j*10+len(b["ids"]))
        for route, v in b["views"].items():
            tests = {}
            for method in ("full", "residual"):
                for group, perm in perms.items():
                    field = fields[route, method][perm[idx]]
                    tests[method+"_"+group] = (v["z"] + up(field)).clamp(0, 1)
            logits = net(torch.cat(list(tests.values())))
            if not torch.isfinite(logits).all():
                raise ValueError("Invalid swap logits")
            answers = logits.argmax(1).view(len(tests), -1).numpy()
            for k, method in enumerate(tests):
                scores[route, method].extend(answers[k] == labels[idx])
            for k, i in enumerate(idx):
                saved.append(dict(sample=ids[i], route=route, label=labels[i],
                                  within=ids[perms["within"][i]], across=ids[perms["across"][i]],
                                  **dict(zip(tests, answers[:, k]))))
        if j % 50 == 0:
            print(j)
    records = []
    for (route, method), hit in scores.items():
        ref = np.array([int(data[route, "ddim"][s]["correct"]) for s in ids])
        records.append(contrast("all", route, method, "ddim", np.array(hit), ref))
        print(route, method, records[-1]["accuracy"])
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "swap_summary.csv", records)
    write(out / "swap.csv", saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(resolve_path(args.output), resolve_path(args.dest))
