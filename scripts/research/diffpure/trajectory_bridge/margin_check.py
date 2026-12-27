"""Offline diagnostic of the semantic tolerance band. No reference or threshold is changed."""
from __future__ import annotations

import argparse
import time
import torch

import experiment as ex
from experiment import s, DOC, TEMP, semantic
import pair_tables as pt
import score


def separation(target, tau):
    """Sufficient top-1 agreement if every centered logit lies inside its tolerance."""
    winner = target.argmax(1)
    lo = target.gather(1, winner[:, None])-tau[winner, None]
    hi = (target+tau).scatter(1, winner[:, None], -torch.inf)
    return (lo[:, 0]-hi.amax(1)) > 0


def reference(tag, route, split, info):
    name = tag.removesuffix("_single")
    if name.startswith("prior_"):
        name = "prior"
    dataset = "dev" if split.endswith("dev") else "test"
    stem = f"references/{name}/{dataset}/{route}"
    ref = s.read(DOC/(stem+".json"))
    f = TEMP/(stem+".pt")
    if ref["vector"] != info["refs"]["v"] or ref["sha256"] != s.sha(f):
        raise ValueError(f"{tag}/{route} incorrect query features")
    data = torch.load(f, weights_only=True, map_location="cpu")["v"]
    if s.ct.fingerprint([data]) != info["refs"]["v"]:
        raise ValueError("Reference content mismatch")
    return data


def images(tag, route, split, info):
    done = s.read(DOC/"measurements"/tag/split/route/"complete.json")
    f = TEMP/"endpoints"/tag/split/(route+".pt")
    if s.sha(f) != done["cache"]:
        raise ValueError("Different restored image cache")
    return s.load(f, [s.json_hash(info)])


def per_image(y, logits, ref, tau, kind):
    top = ref.argmax(1)
    before, after = logits["plain"], logits[kind]
    before_ok, after_ok = before.argmax(1) == y, after.argmax(1) == y
    same = after.argmax(1) == top
    forced = separation(ref, tau)
    slack = (semantic.difference(after, ref).abs()-tau).amax(1)
    start = (semantic.difference(before, ref).abs()-tau).amax(1)
    # Strictly inside, with no numerical padding in the sufficient condition.
    inside = slack <= 0
    if torch.any(forced & inside & ~same):
        raise ValueError("Inconsistent centered score bounds")
    moved = (after-before).abs().amax(1) > 1e-5
    right = top == y
    result = dict(ref_right=right, base_right=before_ok, hit=after_ok, follows=same,
                  separated=forced, starts_inside=start <= 0, ends_inside=inside, moved=moved,
                  kept_wrong=(start <= 0) & ~before_ok & ~after_ok,
                  missed_right=right & ~after_ok, missed_inside=right & ~after_ok & inside,
                  missed_no_edit=right & ~after_ok & ~moved,
                  missed_outside=right & ~after_ok & ~inside, forced_wrong=~right & forced,
                  resisted=~right & after_ok, vulnerable=~right & before_ok, spoiled=~right & before_ok & ~after_ok)
    return result, start, slack


@torch.no_grad()
def analyze(net, ids, tag, route, split, *, device):
    dest = DOC/"tolerance"/split/tag/route
    root = DOC/"measurements"/tag/split/route
    info = s.read(root/"protocol.json")
    thresholds = s.read(DOC/"calibration"/(tag+".json"))
    digest = dict(script=s.sha(__file__), packet=s.json_hash(info), classifier=info["readers"]["res"],
                  thresholds=s.json_hash(thresholds), torch=str(torch.__version__), device=device)
    if (dest/"complete.json").exists():
        done = s.read(dest/"complete.json")
        if done["protocol"] != s.json_hash(digest) or done["rows"] != s.sha(dest/"summary.csv"):
            raise ValueError("Inconsistent tolerance audit")
        return
    readings = pt.records(root, ids)
    y = torch.tensor(readings["plain"]["label"], dtype=torch.long)
    ref = net.backbone.fc(reference(tag, route, split, info).to(device)).cpu()
    if not torch.equal(ref.argmax(1), torch.as_tensor(readings["plain"]["ref"])):
        raise ValueError("Different reference decisions")
    z = images(tag, route, split, info)
    names = [name for name in z if name in ("q90", "q50", "q90_15", "q50_15")]
    logits, discrepant = {}, {}
    for kind in ["plain", *names]:
        v = torch.cat([net(b.to(device)).cpu() for b in z[kind].split(10)])
        discrepant[kind] = int((v.argmax(1) != torch.as_tensor(readings[kind]["res"])).sum())
        if discrepant[kind] > (0 if device != "cpu" else 1):
            raise ValueError("Different output decisions")
        logits[kind] = v
    rows, values = [], []
    for kind in names:
        tau_all = torch.tensor(thresholds["thresholds"][kind.split("_")[0]])
        if s.ct.fingerprint([tau_all]) != info["thresholds"][kind.split("_")[0]]:
            raise ValueError("Calibration table differs from applied thresholds")
        tau = tau_all[-1]
        indicators, initial, residual = per_image(y, logits, ref, tau, kind)
        counts = {k: int(v.sum()) for k, v in indicators.items()}
        rows.append(dict(model=tag, route=route, kind=kind, n=len(y), **counts,
                         mean_tau=round(float(tau.mean()), 8), excess=round(float(residual.relu().mean()), 8),
                         mismatches=discrepant[kind], mismatch_plain=discrepant["plain"]))
        for i, sid in enumerate(ids):
            values.append(dict(sample=sid, label=int(y[i]), kind=kind,
                               initial=round(float(initial[i]), 7), residual=round(float(residual[i]), 7),
                               **{k: int(v[i]) for k, v in indicators.items()}))
    score.save_table(dest/"items.csv.gz", values)
    s.write_rows(dest/"summary.csv", rows)
    s.paths.write_once(dest/"complete.json", dict(**digest, protocol=s.json_hash(digest),
                      rows=s.sha(dest/"summary.csv"), items=s.sha(dest/"items.csv.gz")))
    print(tag, route, "mismatches", discrepant, flush=True)


def main(split, tags, routes, cpu):
    start = time.monotonic()
    spec = s.setup("cpu") if cpu else ex.setup()
    device = "cpu" if cpu else ex.DEVICE
    ids = s.read(DOC/"splits"/(split+".json"))["samples"]
    net = s.paths.classifier(spec, device).eval().requires_grad_(False)
    for tag in tags:
        for route in routes:
            analyze(net, ids, tag, route, split, device=device)
    rows = []
    for file in sorted((DOC/"tolerance"/split).glob("*/*/summary.csv")):
        rows.extend(s.read_csv(file))
    s.write_rows(DOC/"tables"/split/"tolerance.csv", rows)
    print("verified", split, len(rows), round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test", "detail", "single_dev", "single_test"))
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--routes", nargs="+", required=True)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    main(args.split, args.tags, args.routes, args.cpu)
