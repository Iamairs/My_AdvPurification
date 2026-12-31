"""Only read the frozen classifier heads after reconstructing the [0,1] images."""

from observe import (
    CASES,
    cachedir,
    prefix,
    torch,
    ds,
    model,
    sys,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
    json_hash,
)

FIXED = {180: 0.18, 70: 0.15, 100: 0.11}


def variants(pack, sigma, fixed):
    a, p, n, w, z = (pack[k] for k in ("x", "plus", "minus", "ind", "z"))
    m = (p + n) / 2
    g = model.response(p, n, z, sigma)
    core = a + (m - a) / (1.0 - g)
    ind = (p + w) / 2
    h = model.magnitude(p, n, z, sigma)
    alt = {0.18: 0.21, 0.15: 0.27, 0.11: 0.23}[fixed]
    return (
        dict(
            magnitude=model.corrected(a, p, n, h),
            norm_fixed=model.corrected(a, p, n, alt),
            single_fixed=model.corrected(a, p, p, fixed),
            raw=a,
            first=pack["first"],
            base=p,
            other=w,
            positive=model.step(p, p - a),
            ind_debias=(a + (ind - a) / (1 - fixed)).clamp(0, 1),
            ind_texture=model.transfer(ind, p, w),
            independent=ind,
            ind_fixed=model.corrected(a, p, w, fixed),
            mean=m,
            debias=core.clamp(0, 1),
            texture=model.transfer(m, p, n),
            fixed=model.transfer(a + (m - a) / (1 - fixed), p, n),
            ours=model.combine(a, p, n, z, sigma),
        ),
        g.flatten(),
    )


def load(case, level):
    folder = cachedir(case, level)
    identity = ds.cp.read(folder / "protocol.json")
    assert (identity["case"], identity["level"]) == (case, level)
    stamp = json_hash(identity)

    def get(i):
        key = identity["routes"][i]
        pack = ds.mp.cached(folder / f"{i}.pt", dict(identity=stamp, key=key))
        if ds.resources.tensor_digest([pack["x"]]) != identity["images"][key]:
            raise ValueError("Unexpected tensor")
        return pack

    return identity, get


def readers(dataset, info, device):
    if dataset == "mstar":
        cfg = ds.resources.configuration()
        train = ds.cp.read(ds.inference.RECORDS / "classifiers.json")["splits"]["train"]
        spec = cfg["classifier"]
        net, meta = ds.resources.load_classifier(
            spec["checkpoint"], device, train["classes"], expected_data=train, settings=spec
        )
        nets = {"resnet18": net}
        for name in ds.mp.READERS[1:]:
            other, desc = ds.engine.specialist.classifier_for(name, train, device)
            if desc["sha256"] != info["inputs"]["readers"][name]:
                raise ValueError("Unexpected reader")
            nets[name] = other
        assert meta["sha256"] == info["inputs"]["readers"]["resnet18"]
    else:
        cfg = ds.fit.config()
        net, meta = ds.cp.classifier(cfg, ds.cp.samples(cfg, "test"), device)
        nets = {"resnet18": net}
    if meta["sha256"] != info["network"]["reader"]:
        raise ValueError("Classifier mismatch")
    if any(n.training or any(p.requires_grad for p in n.parameters()) for n in nets.values()):
        raise ValueError("Frozen readers required")
    return nets


def projection(diff, delta):
    axes = (1, 2, 3)
    den = delta.square().sum(axes)
    vals = (diff * delta).sum(axes) / den.clamp_min(1.0e-20)
    return [v if d > 0 else None for v, d in zip(vals.tolist(), den.tolist())]


@torch.no_grad()
def score(case, level, device):
    dataset = "mstar" if case.startswith("mstar") else "cifar10"
    info, get = load(case, level)
    nets = readers(dataset, info, device)
    results = {}
    base = {}
    for i, route in enumerate(info["routes"]):
        pack = {k: v.to(device) for k, v in get(i).items()}
        views, g = variants(pack, info["sigma"], FIXED[level])
        if i == 0:
            assert route == "clean"
            base = views
            noise = pack["z"]
        assert torch.equal(pack["z"], noise)
        delta = views["raw"] - base["raw"]
        h = model.magnitude(pack["plus"], pack["minus"], noise, info["sigma"])
        row = dict(g=g.tolist(), h=h.flatten().tolist(), views={})
        for name, x in views.items():
            if not (x.min() >= 0 and x.max() <= 1):
                raise ValueError("Invalid image")
            item = {k: v.tolist() for k, v in ds.quality(dataset, x, base["raw"]).items()}
            item["proj"] = projection(x - base[name], delta)
            item["pred"] = {
                key: torch.cat([net(a).argmax(1) for a in x.split(40)]).tolist()
                for key, net in nets.items()
            }
            row["views"][name] = item
        results[route] = row
        key = route.split("/")[0] if "/" in route else "resnet18"
        print(
            case,
            level,
            route,
            {
                k: sum(a == b for a, b in zip(info["labels"], v["pred"][key]))
                for k, v in row["views"].items()
            },
            flush=True,
        )
    import gzip, json

    folder = ds.DOC / "results"
    name = prefix(case, level)
    atomic_json(folder / (name + ".json"), info)
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (folder / (name + ".json.gz")).write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            for level in CASES[case]:
                score(case, level, ds.cp.only_device())
