"""A development-only second set of ResNet weights and its cached paired examples."""
from pathlib import Path
import time
import sys
import torch

import study as s
import local_observations as data
import reference_masks
import collect_shared as collect
import baseline
from advpur.research.diffpure.shared_restore import structure, cues

ROOT = s.ROOT/"diagnostics"
DEST = s.DOC/"diagnostics"
ROUTES = ("clean", "pgd", "old")


def previous(spec, device):
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]
    path = Path(spec["classifier"]["path"]).parent/Path(old["path"]).name
    net, info = s.paths.load_classifier(path, device, old["classes"])
    fields = ("sha256", "classes", "mean", "std", "architecture", "image_size", "in_channels", "dataset_version",
              "dataset_manifest_sha256")
    if (any(info[k] != old[k] for k in fields) or old["sha256"] == spec["classifier"]["sha256"]
            or old["classes"] != spec["classifier"]["classes"]
            or old["dataset_manifest_sha256"] != spec["classifier"]["dataset_manifest_sha256"]):
        raise ValueError("Wrong validation classifier")
    return net.requires_grad_(False).eval(), old["sha256"]


def key(meta, j):
    return [s.json_hash(meta), j]


def batch(meta, j):
    return s.load(ROOT/f"{j:04d}.pt", key(meta, j))


def config(old, common, local):
    return dict(control=s.json_hash(common), data=s.json_hash(local), source=s.sha(__file__),
                old=old, routes=list(ROUTES), support="support_val")


def metadata():
    meta = s.read(DEST/"protocol.json")
    if (meta != config(meta["old"], collect.metadata("val"), data.metadata("val"))
            or s.read(DEST/"complete.json")["protocol"] != s.json_hash(meta)):
        raise ValueError("Changed diagnostics")
    return meta


@torch.no_grad()
def prepare(spec, device):
    model, identity = s.model(spec, device)
    test, old = previous(spec, device)
    samples, src = data.paired(spec, "val")
    common, local = collect.metadata("val"), data.metadata("val")
    ids = samples["ids"]
    field = data.noise(samples, "val", device)
    if (local != data.config(spec, identity, samples, src, "val", field)
            or common["noise"] != s.ct.fingerprint([field]) or common["ids"] != s.json_hash(ids)):
        raise ValueError("Different observations")
    meta = config(old, common, local)
    s.paths.write_once(DEST/"protocol.json", meta)
    start, counts = time.monotonic(), {k: 0 for k in ROUTES}
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path = ROOT/f"{j:04d}.pt"
        if not s.valid(path, key(meta, j)):
            z = field[sl].to(device)
            cached, observations = collect.batch(common, j), data.batch(local, j)
            if cached["ids"] != observations["ids"] or cached["ids"] != ids[sl]:
                raise ValueError("Unpaired inputs")
            saved = {}
            for rt, name in zip(ROUTES, ("raw", "raw_current", "raw_old")):
                x = samples[name][sl].to(device)
                if rt == "old":
                    u, v = cues.early(model, x, z)
                    f = cues.fields(model, x, observed=(u, v))
                    base = model.generate(x, z)
                    paired = model.correct(base, v)
                else:
                    d = cached["records"][rt]
                    u, v = cues.from_cache(d, device)
                    f = observations["samples"][rt]["cues"].to(device)
                    if not torch.equal(x.cpu(), observations["samples"][rt]["x"]):
                        raise ValueError("Different sample")
                    base, paired = d["ddim"].to(device), d["pair2"].to(device)
                records = dict(x=x, f=f, u=u, v=v, ddim=base, pair=paired, low8=cues.neutral(model, x, 8))
                saved[rt] = {k: t.cpu() for k, t in records.items()}
            s.save(path, dict(ids=ids[sl], y=samples["y"][sl], routes=saved), key(meta, j))
        stored = batch(meta, j)
        if stored["ids"] != ids[sl] or not torch.equal(stored["y"], samples["y"][sl]):
            raise ValueError("Invalid cached samples")
        for rt in ROUTES:
            prediction = test(stored["routes"][rt]["x"].to(device)).argmax(1)
            counts[rt] += int((prediction.cpu() == stored["y"]).sum())
        if j % 100 == 0:
            print(j, round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(meta), old_reader_hits=counts))
    print(counts)


def groups(meta, spec, device):
    samples, _ = data.paired(spec, "val")
    support = reference_masks.get(spec, "val", samples["ids"])
    for j in range(0, 413, s.BS):
        sl = slice(j, j+s.BS)
        stored = batch(meta, j)
        if samples["ids"][sl] != stored["ids"] or not torch.equal(samples["y"][sl], stored["y"]):
            raise ValueError("Changed paired samples")
        clean = samples["raw"][sl].to(device)
        area = support[sl].to(device)
        masks = area, structure.masks(clean, area)
        for rt in ROUTES:
            d = {k: v.to(device) for k, v in stored["routes"][rt].items()}
            yield j, rt, d, stored["ids"], stored["y"].to(device), clean, masks


def measure(nets, rt, images, x, y, ids, clean, masks):
    for name, image in images:
        out = baseline.packed_metrics(nets, image, y, clean, x, masks)
        out["linf"] = (image-x).abs().flatten(1).amax(1).mul(255).tolist()
        for i, sid in enumerate(ids):
            yield dict(sample=sid, label=int(y[i]), route=rt, method=name,
                       **{k: row[i] for k, row in out.items()})


def summary(rows, dest):
    groups = {}
    for r in rows:
        groups.setdefault((r["route"], r["method"]), []).append(r)
    first, result = None, []
    for (rt, method), vals in groups.items():
        ids = [(r["sample"], r["label"]) for r in vals]
        if first is None:
            first = ids
        if not (first == ids and len(ids) == len(set(ids)) == 413):
            raise ValueError("Wrong denominator")
        count = {k: sum(r[k] == r["label"] for r in vals) for k in ("res", "other")}
        means = {k: round(sum(r[k] for r in vals)/413, 7) for k in vals[0]
                 if k not in ("res", "other", "sample", "label", "method", "route")}
        result.append(dict(route=rt, method=method, n=413, **count, **means))
    s.write_rows(dest/"scores.csv", result)
    s.write_rows(dest/"items.csv", rows)
    for r in result:
        if r["route"] == "old":
            print(r["method"], r["res"], r["other"], r["rmse"], r["ssim"])


if __name__ == "__main__":
    d = sys.argv[1]
    prepare(s.setup(d), d)
