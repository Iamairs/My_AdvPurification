"""Evaluate channel-specific changes on frozen inputs with matched fields."""

import gzip
import json
import sys
import torch

import cifar_channels_dct as bands
from cifar_channels_features import Capture
from cifar_channels_collect import c, SPECS, DOC
from cifar_refine_score import prepare, comparison, pilot, record, response, read, ds, cr, f
from cifar_align_score import direction
from advpur.research.diffpure.paired_displacement import cifar_channels as ch

BASE = ("raw", "single", "mean", "anchor", "core", *f.METHODS)
KEYS = BASE + tuple(
    k + suffix for k in f.METHODS for suffix in ("_new", "_fix", "_split", "_plain", "_no_texture")
)
BANDS = ("raw", "anchor", "core") + tuple(
    k + suffix for k in f.METHODS for suffix in ("_new", "_fix", "_split")
)


def generate(pur, pack, z, obs, sigma):
    def predict(q, t=f.LEVEL):
        return torch.cat([f.observe(pur, piece, t) for piece in q.split(c.BATCH)])

    a, b = pack["raw"], obs["anchor"]
    s, views, parts = comparison(pack, z, obs, sigma)
    views = {k: v for k, v in views.items() if k in BASE or k.endswith("_new")}
    views.update(anchor=b, core=s["core"].clamp(0, 1))
    for name in f.METHODS:
        for main in (True, False):
            q = views[name + "_new"] if main else parts[name][0].clamp(0, 1)
            y = ch.local.align(q, b, predict(q))
            p = predict(y)
            t = predict(0.5 * (y + b))
            u = predict(0.5 * (y + a))
            ref, leak, fine = ch.changes(y, b, p, t, u)
            split = ch.update(y, ref, leak, fine)
            if not main:
                views[name + "_bare"] = q
                views[name + "_bare_fix"] = y
                views[name + "_no_texture"] = split
                continue
            # Explicit, independently observable alternatives. All have identical DDIM paths.
            mixed = predict(0.5 * (y + a), 18)
            light = ref - leak
            controls = dict(
                fix=y,
                split=split,
                light=y + light,
                colour=y + fine,
                uncorrected=y + ref + fine,
                opposite=y + ref + leak + fine,
                raw=y + 0.5 * (a - y),
                plain=y + 0.5 * (b - y),
                direct=ch.intensity(y) + ch.colour(b),
                linear=y + 0.5 * ch.intensity(b - y) + fine,
                low_order=y + light + ch.colour(ch.high(b - y)),
                shifted=y + (light + fine).roll((16, 16), (2, 3)),
                grey=y + ref,
                denoise=mixed,
                boost=2 * mixed - y,
            )
            for tag, out in controls.items():
                views[name + "_" + tag] = out.clamp(0, 1)
    return views


def diagnostics(views, x):
    out = {}
    for name in f.METHODS:
        for tag in ("split", "light", "colour", "shifted", "plain"):
            out[name + "_" + tag] = direction(views[name + "_fix"], views[name + "_" + tag], x)
        out[name + "_counter"] = direction(views[name + "_uncorrected"], views[name + "_split"], x)
    return out


@torch.no_grad()
def score(case):
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
    if case in ("dev", "oldfield"):
        prev, old = read(DOC.parent / "align" / f"{case}.json.gz")
        assert prev["images"] == info["images"] and prev["field"] == info["field"]
    else:
        prev = ds.cp.read(DOC.parent / "align/audit.json")
        assert set(prev["ids"]) <= set(info["inputs"]["excluded"])
    capture = Capture(net)
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        views = generate(pur, pack, z, obs, info["sigma_top"])
        if not i:
            assert route == "clean"
            x = pack["raw"]
            clean = views
        rows = {}
        features = {}
        for name, out in views.items():
            if name in KEYS or name.endswith(("_bare", "_bare_fix")):
                row, features[name] = capture.observe(
                    lambda: record(out, x, nets, y, name in KEYS), baseline=(not i and name == "raw")
                )
            else:
                row = record(out, x, nets, y, False)
            row.pop("local_std")
            if i:
                row.update(response(out, clean[name], pack["raw"] - x))
            rows[name] = row
        if case in ("dev", "oldfield"):
            for name in BASE + tuple(k + suffix for k in f.METHODS for suffix in ("_new", "_fix")):
                assert rows[name]["pred"] == old[route]["views"][name]["pred"]
        results[route] = dict(views=rows, diagnostic=diagnostics(views, x), features=features)
        if i:
            results[route]["bands"] = bands.analyze(views, clean, x, BANDS)
        summary = {
            k: sum(a == b for a, b in zip(info["labels"], v["pred"], strict=True))
            for k, v in rows.items()
            if k in BASE or k.endswith(("_new", "_fix", "_split"))
        }
        print(case, route, summary, flush=True)
    DOC.mkdir(exist_ok=True, parents=True)
    config = dict(
        denoiser=f.LEVEL,
        reference_mix=0.5,
        input_mix=0.5,
        subtraction=0.5,
        highpass_order=2,
        boundary="reflect",
        kernel=[0.25, 0.5, 0.25],
        bands=[16, 24],
        boost_control=18,
    )
    c.atomic_json(DOC / f"{case}.json", dict(info, channels=config))
    content = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (DOC / f"{case}.json.gz").write_bytes(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or SPECS:
            score(case)
