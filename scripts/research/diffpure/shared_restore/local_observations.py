"""Cache training and development features for spatial readouts. Never open test inputs."""
import sys
import time

import torch
from torch.nn import functional as F

import study as s
import collect_shared as collect
from advpur.research.diffpure.shared_restore import cues, fusion

ROOT = s.ROOT/"local_data"
DEST = s.DOC/"local_data"
ROUTES = {"train": ("clean", "pgd", "old", "color0", "color1", "color2"), "val": s.DEV}
SEED = 17315
RATE = 8/255


def color(clean, variant, seed):
    """Independent stationary random fields. No gradients or classifier in this corruption."""
    rng = torch.Generator(device="cpu").manual_seed(seed+100000*variant)
    n = len(clean)
    def draw(side):
        return torch.randn(n, 1, side, side, generator=rng)
    def spatial(side):
        return F.interpolate(draw(side), size=clean.shape[-2:], mode="bilinear", align_corners=False)
    def uniform():
        return torch.rand(n, 1, 1, 1, generator=rng)
    fine = draw(128)
    scale = uniform()
    coarse = spatial(32)*(1-scale)+spatial(8)*scale
    # Change both the correlation scale and the marginal, independently per sample.
    weight = (.1, .4, .75)[variant]+.3*(uniform()-.5)
    field = fine*(1-weight)+coarse*weight
    sigma = field.flatten(1).square().mean(1).sqrt()[:, None, None, None]
    delta = RATE*(.6+.4*uniform())*torch.tanh((.7+4*uniform())*field/sigma)
    return (clean+delta).clamp(0, 1)


def paired(spec, split):
    if split not in ROUTES:
        raise ValueError("Only training and development pairs allowed")
    cohort = s.capture.dev_data(spec, split)
    protocol = s.read(s.paths.OUT/"cache"/split/"protocol.json")
    ids = cohort["ids"]
    n = {"train": 2334, "val": 413}[split]
    if (len(set(ids)) != n or len(ids) != n or s.json_hash(ids) != s.read(s.capture.OUT/split/"protocol.json")["ids"]
            or not all(i.startswith(split+"/") for i in ids) or protocol["source"] != s.PARENT
            or protocol["current_sha"] != spec["classifier"]["sha256"]
            or protocol["old_manifest"] != s.sha(s.paths.PAIRS/"manifest.json")
            or protocol["config"]["epsilon"] != RATE or protocol["config"]["steps"] != 10):
        raise ValueError("Wrong pairing protocol")
    for route in ("raw_current", "raw_old"):
        if (cohort[route]-cohort["raw"]).abs().max() > RATE+2e-6:
            raise ValueError("Invalid pair")
    return cohort, s.json_hash(protocol)


def config(spec, identity, data, pairs, split, field):
    return dict(control=s.protocol(spec, identity), split=split, ids=s.json_hash(data["ids"]), pairs=pairs,
                routes=list(ROUTES[split]), channels=list(cues.FIELDS), batch=s.BS, color_seed=SEED,
                field=s.ct.fingerprint([field]), source=s.ct.fingerprint([data["raw"], data["raw_current"], data["raw_old"]]),
                code=s.signatures(__file__, cues.__file__, fusion.__file__))


def metadata(split):
    meta = s.read(DEST/(split+".json"))
    if (meta["split"] != split or meta["routes"] != list(ROUTES[split])
            or meta["code"] != s.signatures(__file__, cues.__file__, fusion.__file__)
            or s.read(DEST/(split+"_complete.json"))["protocol"] != s.json_hash(meta)):
        raise ValueError("Observations changed")
    return meta


def batch(meta, j):
    return s.load(ROOT/meta["split"]/f"{j:04d}.pt", [s.json_hash(meta), j])


def inputs(data, split, j):
    sl = slice(j, j+s.BS)
    x = data["raw"][sl]
    values = {"clean": x, "pgd": data["raw_current"][sl]}
    if split == "train":
        values["old"] = data["raw_old"][sl]
        values.update({f"color{i}": color(x, i, SEED+j) for i in range(3)})
    return values


def noise(data, split, device):
    tensors = []
    for j in range(0, len(data["ids"]), s.capture.BS):
        rng = torch.Generator(device=device).manual_seed(s.capture.SEEDS[split]+j)
        shape = data["raw"][j:j+s.capture.BS].shape
        tensors.append(torch.randn(shape, device=device, generator=rng).cpu())
    return torch.cat(tensors)


@torch.no_grad()
def main(model, identity, spec, device, split):
    start = time.monotonic()
    data, pairs = paired(spec, split)
    ids = data["ids"]
    field = noise(data, split, device)
    meta = config(spec, identity, data, pairs, split, field)
    s.paths.write_once(DEST/(split+".json"), meta)
    shared = collect.metadata("val") if split == "val" else None
    if shared is not None and (meta["field"] != shared["noise"] or meta["ids"] != shared["ids"]):
        raise ValueError("Wrong observation alignment")
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path, key = ROOT/split/f"{j:04d}.pt", [s.json_hash(meta), j]
        if not s.valid(path, key):
            z = field[sl].to(device)
            cached = collect.batch(shared, j)["records"] if shared else {}
            rows = {}
            for route, x in inputs(data, split, j).items():
                obs = cues.from_cache(cached[route], device) if shared else None
                v = cues.fields(model, x.to(device), z, observed=obs)
                if j == 0:
                    if shared:
                        torch.testing.assert_close(v, cues.fields(model, x.to(device), z), atol=0, rtol=0)
                    for name in ("input", "low", "early"):
                        control = cues.fields(model, x.to(device), z, mode=name)
                        torch.testing.assert_close(control, cues.masked(v, name), atol=0, rtol=0)
                if not torch.isfinite(v).all() or x.max() > 1 or x.min() < 0:
                    raise ValueError("Invalid fields")
                rows[route] = dict(x=x.clone(), cues=v.cpu())
            s.save(path, dict(ids=ids[sl], samples=rows), key)
        stored = batch(meta, j)
        if stored["ids"] != ids[sl] or tuple(stored["samples"]) != ROUTES[split]:
            raise ValueError("Unpaired examples")
        if j % 200 == 0 or j+s.BS >= len(ids):
            print(split, min(j+s.BS, len(ids)), round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    s.paths.write_once(DEST/(split+"_complete.json"), dict(protocol=s.json_hash(meta), n=len(ids), total=len(ids)*len(ROUTES[split])))


if __name__ == "__main__":
    d = sys.argv[1]
    settings = s.setup(d)
    m, ident = s.model(settings, d)
    for name in sys.argv[2:]:
        main(m, ident, settings, d, name)
