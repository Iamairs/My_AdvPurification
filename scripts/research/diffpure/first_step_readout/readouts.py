"""Decode the same validation tensors with frozen, shifted, linear and learned mappings."""
import math

import torch

import archives
import collect
import noise_control as noise
import observe as obs
import probes
from observe import DOC, ROOT, s

SEEDS = probes.SEEDS
RIDGE = .1


def context():
    spec, dev, field, _ = obs.setup()
    meta = obs.metadata()
    train = probes.source(spec)
    conf = probes.config(train, spec["splits"])
    nconf = noise.config(train, meta[0]["sigma"]["100"])
    if (s.read(DOC/"features.json") != collect.config(meta)
            or s.read(DOC/"probes.json") != conf or s.read(DOC/"noise.json") != nconf
            or s.read(DOC/"probe_complete.json")["protocol"] != s.json_hash(conf)
            or s.read(DOC/"noise_complete.json")["protocol"] != s.json_hash(nconf)):
        raise ValueError("Different training or validation protocol")
    ref = collect.read_features(meta, dev["ids"])
    fit = s.load(*noise.inputs(nconf))["data"]
    if {k: s.ct.fingerprint([v]) for k, v in fit.items()} != s.read(DOC/"noise_complete.json")["inputs"]:
        raise ValueError("Changed Gaussian training data")
    net = s.paths.classifier(spec, "cpu").eval().requires_grad_(False)
    return dict(spec=spec, dev=dev, field=field, train=train, conf=conf, nconf=nconf, meta=meta,
                stats=ref, control=fit, fc=net.backbone.fc)


def fitted(ctx):
    """All transforms below use training-only statistics. No tuning on validation or test."""
    train = ctx["train"]
    fitted = {name: {seed: probes.get_model(ctx["conf"], name, seed) for seed in SEEDS}
              for name in probes.CONTROLS}
    for name in ("gaussian", "raw"):
        fitted[name] = {seed: noise.read_net(ctx["nconf"], name, seed) for seed in SEEDS}
    for rows in ("training.csv", "noise_train.csv"):
        for record in s.read_csv(DOC/rows):
            model = fitted[record["kind"]][int(record["seed"])]
            if record["state"] != s.ct.fingerprint(list(model.encoder.parameters())+list(model.head.parameters())):
                raise ValueError("Changed probe state")
    reader = train["reader"]
    for part in ("encoder", "head"):
        source, check = getattr(reader, part), getattr(fitted["full"][SEEDS[0]], part)
        for a, b in zip(source.parameters(), check.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    return fitted


def simple(train, x):
    """The first 512 entries are exactly the means seen by the native classifier."""
    a, b = train["observed"], train["clean"]
    ma, mb = a[:, :512].mean(0), b.mean(0)
    scale = b.std(0, unbiased=False) / a[:, :512].std(0, unbiased=False).clamp_min(1e-5)
    yield "shift", x[:, :512]-ma+mb
    yield "scale", (x[:, :512]-ma)*scale+mb
    for name, width in (("linear_mean", 512), ("linear", 1024)):
        z = probes.STUDY.emb.standardize(a, a)[:, :width]/math.sqrt(width)
        q = probes.STUDY.emb.standardize(a, x)[:, :width]/math.sqrt(width)
        yield name, s.dual.reg.ridge(z, b, q, RIDGE)


def outputs(ctx, nets):
    """Map all views on the same chips. A 'pair' combines two post-regression vectors."""
    train = ctx["train"]
    reader = train["reader"]
    data = ctx["stats"]
    packed = {key: torch.cat([data[rt][key] for rt in obs.ROUTES]) for key in collect.VIEWS}
    vectors = {rt: {} for rt in obs.ROUTES}

    def add(name, seed, v):
        if v.shape != (len(obs.ROUTES)*len(ctx["dev"]["ids"]), 512) or not v.isfinite().all():
            raise ValueError("Invalid output")
        for rt, t in zip(obs.ROUTES, v.chunk(len(obs.ROUTES)), strict=True):
            vectors[rt][name, seed] = t

    for name in ("raw", "gaussian_plus", "first_plus", "first_minus"):
        add(name, 0, packed[name][:, :512])
    for name, val in simple(train, packed["first_plus"]):
        add(name, 0, val)
    for name, group in nets.items():
        is_probe = name in probes.CONTROLS
        fit = train["observed"] if is_probe else ctx["control"][name]
        keys = ["first_plus"] if is_probe else ["raw" if name == "raw" else "gaussian_plus"]
        if name in ("full", "gaussian"):
            keys.append(keys[0].replace("_plus", "_minus"))
        xs = [probes.STUDY.emb.standardize(fit, packed[k]) for k in keys]
        if is_probe:
            xs = [probes.features(z, name) for z in xs]
        for seed, net in group.items():
            vs = [net(z)*reader.output_scale+reader.output_center for z in xs]
            add("mlp_"+name, seed, vs[0])
            if len(vs) == 2:
                add("minus_"+name, seed, vs[1])
                add("pair_"+name, seed, .5*(vs[0]+vs[1]))
    return vectors


def verify(ctx, vectors):
    ids, y = ctx["dev"]["ids"], ctx["dev"]["y"]
    archived = {(r["sample"], r["route"]): int(r["archived"]) for r in s.read_csv(DOC/"replay.csv")}
    if len(archived) != len(ids)*len(obs.ROUTES):
        raise ValueError("Missing validation predictions")
    maximum = 0.
    for j in range(0, len(ids), obs.BATCH):
        sl = slice(j, j+obs.BATCH)
        for rt, item in obs.batch(ctx["meta"], j, ids[sl]).items():
            for sign, method in (("plus", "mlp_full"), ("minus", "minus_full")):
                new, old = vectors[rt][method, SEEDS[0]][sl], item[sign]["vector"]
                torch.testing.assert_close(new, old, rtol=1e-5, atol=5e-6)
                maximum = max(maximum, float((new-old).abs().max()))
    for rt, items in vectors.items():
        pred = ctx["fc"](items["pair_full", SEEDS[0]]).argmax(1)
        if pred.tolist() != [archived[sid, rt] for sid in ids]:
            raise ValueError("Failed to reproduce archived paired prediction")
        print(rt, "pair correct", int((pred == y).sum()), "of", len(y))
    return maximum


def manifest(ctx):
    return dict(stage="post hoc SOC validation only", samples=s.json_hash(ctx["dev"]["ids"]),
                features=s.json_hash(collect.config(ctx["meta"])), fit=s.json_hash(ctx["conf"]),
                controls=s.json_hash(ctx["nconf"]), penalty=RIDGE, seeds=list(SEEDS),
                code=s.signatures(__file__, probes.__file__, noise.__file__, s.dual.reg.__file__))


def obtain(ctx):
    cfg = manifest(ctx)
    file, key = ROOT/"vectors.pt", [s.json_hash(cfg)]
    if not s.valid(file, key):
        results = outputs(ctx, fitted(ctx))
        error = verify(ctx, results)
        s.save(file, dict(vectors=results, max_abs=error), key)
    data = s.load(file, key)
    s.paths.write_once(DOC/"readouts.json", dict(**cfg, max_abs=data["max_abs"]))
    return data["vectors"]


if __name__ == "__main__":
    with torch.no_grad():
        obtain(context())
