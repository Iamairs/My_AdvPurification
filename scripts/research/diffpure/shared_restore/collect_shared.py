"""Shared-weight baseline. Run the entire reverse path and replay both endpoints."""
import argparse
import time

import torch

import study as s

STAGES = (1, 5, 10)


def key(info, j):
    return [s.json_hash(info), j]


def config(spec, module, split, ids, y, field):
    return dict(**s.protocol(spec, module), split=split, ids=s.json_hash(ids), labels=s.json_hash(y.tolist()),
                noise=s.ct.fingerprint([field]), noise_seed=772 if split == "test" else s.capture.SEEDS[split],
                steps_kept=list(STAGES), routes=list(s.TEST if split == "test" else s.DEV),
                script=s.sha(__file__), nfe=dict(single=21, pair2=22, ddim=20))


def folder(split):
    return s.ROOT/"shared"/split


def metadata(split):
    info = s.read(s.DOC/f"shared_{split}.json")
    if info["script"] != s.sha(__file__) or info["split"] != split or info["model"]["model"] != s.SEED:
        raise ValueError("Shared-weight protocol mismatch")
    return info


def batch(info, j):
    return s.load(folder(info["split"])/f"{j:04d}.pt", key(info, j))


def recover(model, x, eps):
    estimates = []
    def keep(z):
        estimates.append(((z+1)*.5).clamp(0, 1) if len(estimates)+1 in STAGES else None)
        return z
    pur = model.purifier
    z = ((pur._reverse(s.feedback.initial(pur, x, eps), denoised_fn=keep)+1)*.5).clamp(0, 1)
    if len(estimates) != 20:
        raise ValueError("Unexpected reverse count")
    return z, {f"step{i}": estimates[i-1] for i in STAGES}


def check_replay(model, x, eps, out):
    for method, count in (("single", 21), ("pair2", 22)):
        times = []
        hook = model.purifier.model.register_forward_hook(lambda m, args, _: times.append(int(args[1][0])))
        try:
            actual = model(x, eps, paired=method == "pair2")
        finally:
            hook.remove()
        grid = torch.linspace(0, 179, 20).round().long().flip(0).tolist()
        if times != [179]*(count-20)+grid:
            raise ValueError(f"Incorrect U-Net calls {times}")
        torch.testing.assert_close(actual, out[method], atol=0, rtol=0)


@torch.no_grad()
def run(model, identity, spec, device, split):
    start = time.monotonic()
    ids, y, views, field = s.cohort(spec, split, device)
    info = config(spec, identity, split, ids, y, field)
    s.paths.write_once(s.DOC/f"shared_{split}.json", info)
    ref = {}
    if split == "test":
        for r in s.read_csv(s.dual.DEST/"items.csv"):
            ref[r["route"], r["method"], r["sample"]] = int(r["reference"])
        if len(ref) != 5*2*len(ids):
            raise ValueError("Wrong number of historical paired references")
    counts = {rt: {} for rt in info["routes"]}
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path = folder(split)/f"{j:04d}.pt"
        if not s.valid(path, key(info, j)):
            eps = field[sl].to(device)
            records = {}
            for route in info["routes"]:
                x = views[route][sl].to(device)
                up, first = model.observe(x, eps)
                um, second = model.observe(x, -eps)
                base, estimates = recover(model, x, eps)
                both = (first+second)*.5
                values = dict(ddim=base, single=model.correct(base, first), pair2=model.correct(base, both),
                              plus=up, minus=um, **estimates, vplus=first, vminus=second)
                if j == 0 or j+s.BS >= len(ids):
                    check_replay(model, x, eps, values)
                if not all(torch.isfinite(z).all() for z in values.values()):
                    raise ValueError(f"Nonfinite observation {j}, {route}")
                records[route] = {k: v.cpu() for k, v in values.items()}
            s.save(path, dict(ids=ids[sl], y=y[sl], records=records), key(info, j))
        stored = batch(info, j)
        if stored["ids"] != ids[sl] or not torch.equal(y[sl], stored["y"]):
            raise ValueError("Inconsistent sample order")
        for rt, record in stored["records"].items():
            plus = record["vplus"].to(device)
            for method, v in (("single", plus), ("pair2", (plus+record["vminus"].to(device))*.5)):
                preds = model.classifier.backbone.fc(v).argmax(1).tolist()
                for sid, p in zip(stored["ids"], preds):
                    if split == "test" and ref.pop((rt, method, sid)) != p:
                        raise ValueError(f"Different shared reference {sid}, {method}")
                counts[rt][method] = counts[rt].get(method, 0)+sum(p == t for p, t in zip(preds, y[sl].tolist()))
        if j % 100 == 0 or j+s.BS >= len(ids):
            print(split, min(j+s.BS, len(ids)), len(ids), round(time.monotonic()-start, 1),
                  s.gpu_memory(device), flush=True)
    if ref:
        raise ValueError("Unmatched original references")
    s.paths.write_once(s.DOC/f"shared_{split}_complete.json",
                       dict(protocol=s.json_hash(info), n=len(ids), hits=counts, reference_differences=0 if split=="test" else None))
    print(split, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("splits", nargs="+", choices=("val", "test"))
    args = p.parse_args()
    protocol = s.setup(args.device)
    shared, model_info = s.model(protocol, args.device)
    for name in args.splits:
        run(shared, model_info, protocol, args.device, name)
