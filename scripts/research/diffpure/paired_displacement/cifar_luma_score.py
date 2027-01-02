"""Post-hoc low-energy controls on exactly the two existing fields, without new images."""

import json
import sys
import torch

from advpur.research.diffpure.paired_displacement import cifar_luma as lm
from cifar_channels_collect import DOC as PREVIOUS, SPECS, c
from cifar_channels_features import Capture
from cifar_luma_archive import write_scores
from cifar_refine_score import prepare, comparison, pilot, read, ds, f, m, cr, record, response
from cifar_align_score import direction, independent

DOC = PREVIOUS / "luma"
CASES = ("colour", "colour_repeat", "dev", "oldfield")
FOCUS = (
    "luma",
    "base",
    "half",
    "colour",
    "project",
    "along",
    "small",
    "reversed",
    "white",
    "mix",
    "no_fit",
    "real",
    "edge_half",
    "blend",
    "blend_shift",
    "blend_flipped",
    "blend_self",
    "blend_fit",
    "blend_anchor",
    "blend_noise",
    "plain_edge",
    "plain_sharp",
    "base_sharp",
    "anchor_sharp",
)
lum = lm.ch.intensity


def fit(detail, residual, *, omit=False):
    """Bounded scalar regression on local windows, applied at each centre."""

    def total(v):
        pooled = torch.nn.functional.avg_pool2d(v, 5, 1, 2, divisor_override=1)
        return pooled - v if omit else pooled

    v = detail.mean(1, keepdim=True)
    r = residual.mean(1, keepdim=True)
    gain = (total(v * r) / total(v.square()).clamp_min(1.0e-8)).clamp(-1.0, 1.0)
    return gain * detail


def modify(bare, w, d, y, b, a, noise):
    v = 0.5 * (w + b)
    light = lum(d)
    edge = lm.matched_edge(b, light)
    step = fit(light, a - v)
    plain = y + 0.5 * (b - y)
    unit = torch.full_like(light, 1 / 255)
    sharpen = lm.matched_edge(b, unit)
    # Interventions that keep only one source of information.
    return dict(
        base=v,
        luma=lm.combine(w, b, d),
        half=v + 0.5 * light,
        colour=v + (d - light),
        full=v + d,
        reversed=v - light,
        white=v + m.match(lum(noise), light),
        shifted=v + light.roll((16, 16), (2, 3)),
        no_fit=0.5 * (bare + b) + light,
        small=v + 0.5 * d,
        mix=v + lum(y - w),
        remove=y - lm.ch.colour(y - w),
        project=v + step,
        project_rev=v - step,
        project_out=v + fit(light, a - v, omit=True),
        project_anchor=v + fit(light, b - v),
        along=v + m.match(light, step),
        real=v + edge,
        edge_half=v + 0.5 * edge,
        blend=lm.blend(w, b, d),
        blend_shift=v + 0.5 * (light + edge.roll((16, 16), (2, 3))),
        blend_flipped=v + 0.5 * (light - edge),
        blend_self=v + 0.5 * (light + lm.matched_edge(v, light)),
        blend_fit=w + 0.5 * (light + edge),
        blend_anchor=b + 0.5 * (light + edge),
        blend_noise=v + 0.5 * (m.match(lum(noise), light) + edge),
        plain_edge=plain + 0.5 * edge,
        plain_sharp=plain + sharpen,
        base_sharp=v + sharpen,
        anchor_sharp=b + sharpen,
    )


def generate(pur, pack, z, obs, noise, sigma):
    def predict(q):
        return torch.cat([f.observe(pur, part) for part in q.split(c.BATCH)])

    a, b = pack["raw"], obs["anchor"]
    _, views, parts = comparison(pack, z, obs, sigma)
    out = {}
    for name, (u, d) in parts.items():
        bare = u.clamp(0, 1)
        q = views[name + "_new"]
        w = lm.local.align(bare, b, predict(bare))
        y = lm.local.align(q, b, predict(q))
        out[name + "_plain"] = (y + 0.5 * (b - y)).clamp(0, 1)
        for tag, val in modify(bare, w, d, y, b, a, noise).items():
            out[name + "_" + tag] = val.clamp(0, 1)
    return out


@torch.no_grad()
def score(case):
    if case not in CASES:
        raise ValueError(case)
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    noise, meta = independent(info, z)
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
    old, previous = read(PREVIOUS / f"{case}.json.gz")
    assert all(old[k] == json.loads(json.dumps(v)) for k, v in info.items())
    capture = Capture(net)
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        views = generate(pur, pack, z, obs, noise, info["sigma_top"])
        if not i:
            assert route == "clean"
            x = pack["raw"]
            capture.observe(lambda: record(x, x, nets, y, False), baseline=True)
            clean = views
        rows, features = {}, {}
        for key, image in views.items():
            tag = key.split("_", 1)[1]
            extra = tag in FOCUS or tag == "plain"
            if extra:
                row, features[key] = capture.observe(lambda: record(image, x, nets, y, True))
            else:
                row = record(image, x, nets, y, False)
            row.pop("local_std")
            if i:
                row.update(response(image, clean[key], pack["raw"] - x))
            if tag == "plain":
                reference = previous[route]["views"][key]
                assert row["pred"] == reference["pred"] and row["other"] == reference["other"]
                torch.testing.assert_close(
                    torch.tensor(row["rmse"]), torch.tensor(reference["rmse"]), atol=2.0e-6, rtol=0.0
                )
            else:
                rows[key] = row
        diag = {
            k: direction(views[k.split("_")[0] + "_base"], v, x)
            for k, v in views.items()
            if not k.endswith("_base")
        }
        results[route] = dict(views=rows, diagnostic=diag, features=features)
        print(case, route, "matched three readers on the reference averages", flush=True)
    DOC.mkdir(parents=True, exist_ok=True)
    config = dict(
        energy="equal_channel",
        strength=1.0,
        base_weight=0.5,
        regression=5,
        independent=meta,
        blend_weight=0.5,
        sharp_rms=1 / 255,
        edge="equal-channel binomial highpass fitted to per-image RMS",
    )
    c.atomic_json(DOC / f"{case}.json", dict(info, luma=config))
    write_scores(DOC / f"{case}.npz", results)


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            score(case)
