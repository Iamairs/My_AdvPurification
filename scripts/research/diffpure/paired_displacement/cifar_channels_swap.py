"""Offline layer-one interventions. Do not insert this analysis into the inference path."""

import gzip
import json
import sys
import torch

from torch.nn.functional import cosine_similarity
from cifar_channels_collect import DOC, SPECS, c
from cifar_refine_score import prepare, comparison, pilot, read, ds, m, cr
from cifar_align_score import independent
from cifar_channels_features import distance

EPS = 1.0e-6
CASES = ("colour", "colour_repeat")


def split(x):
    std, mu = torch.std_mean(x, (2, 3), correction=0, keepdim=True)
    return mu, std, (x - mu) / std.clamp_min(EPS)


def factorized(base, texture):
    """All two-source combinations of mean, standard deviation and spatial pattern.

    A channel with zero variance has no defined pattern. In this case carry over
    the centred response of the pattern's source. The table records the fraction of these channel/image pairs.
    """
    u, r, h = split(base)
    v, s, g = split(texture)
    parameters = [(u, v), (r, s), (h, g)]
    for i in range(8):
        mask = f"{i:03b}"
        pi = int(mask[-1])
        if i in (0, 7):
            yield mask, base if i == 0 else texture
            continue
        mu, amp, pattern = [entry[int(a)] for a, entry in zip(mask, parameters, strict=True)]
        stable = parameters[1][pi] > EPS
        raw = base if pi == 0 else texture
        yield mask, mu + torch.where(stable, amp * pattern, raw - parameters[0][pi])


def variants(left, right):
    for key, v in factorized(left, right):
        yield key, v
        if key in ("110", "001"):
            yield "nonnegative_" + key, v.relu()
    for tag, a, b in [("scale", left, right), ("undo_scale", right, left)]:

        def rms(q):
            return q.square().mean((2, 3), keepdim=True).sqrt()

        den = rms(a)
        yield tag, a * torch.where(den > EPS, rms(b) / den.clamp_min(EPS), 1.0)
    # Same vectors of channel-wise changes, but assigned to the wrong channels.
    a, b, _ = split(left)
    u, v, _ = split(right)
    delta = (u - a).roll(32, 1)
    factor = torch.where(b > EPS, v / b.clamp_min(EPS), 1.0).roll(32, 1)
    yield "permuted", ((left - a) * factor + a + delta).relu()


def early(model, images):
    unit = model.backbone
    out = []
    for x in images.split(c.BATCH):
        h = unit.conv1(model.normalize(x))
        h = unit.maxpool(unit.relu(unit.bn1(h)))
        out.append(unit.layer1(h))
    return torch.cat(out)


def late(model, h):
    unit = model.backbone
    outputs = []
    for part in h.split(c.BATCH):
        v = unit.layer4(unit.layer3(unit.layer2(part)))
        outputs.append(unit.avgpool(v).flatten(1))
    v = torch.cat(outputs)
    return v, torch.cat([unit.fc(piece) for piece in v.split(c.BATCH)])


def measure(net, h, base, truth, y):
    vector, logits = late(net, h)
    pred = logits.argmax(dim=1)
    best = logits.scatter(1, y[:, None], float("-inf")).amax(1)
    margin = logits.gather(1, y[:, None]).flatten() - best
    return dict(
        pred=pred.tolist(),
        margin=margin.tolist(),
        deep=cosine_similarity(vector, truth, dim=1).tolist(),
        negative=(h < 0).float().mean((1, 2, 3)).tolist(),
        flat=(h.std((2, 3), correction=0) <= EPS).float().mean(1).tolist(),
        **{k: v.tolist() for k, v in distance(h, base).items()},
    )


def images(base, d, z):
    return dict(
        shift=(base + d.roll((16, 16), (2, 3))).clamp(0, 1),
        reverse=(base - d).clamp(0, 1),
        white=(base + m.match(z, d)).clamp(0, 1),
        achromatic=(base + m.match(z.mean(1, keepdim=True).expand_as(z), d)).clamp(0, 1),
        chromatic=(base + m.match(z - z.mean(1, keepdim=True), d)).clamp(0, 1),
    )


@torch.no_grad()
def run(case):
    if case not in CASES:
        raise ValueError("Unexpected cohort")
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    noise, meta = independent(info, z)
    old, scores = read(DOC / f"{case}.json.gz")
    assert old["field"] == info["field"] and old["images"] == info["images"]
    y = torch.tensor(info["labels"], device=device)
    readers = {name: cr.load(name, device) for name in cr.FILES}
    x = get(0)["raw"]
    true_early = early(net, x)
    true_late, base_logits = late(net, true_early)
    assert base_logits.argmax(1).tolist() == scores["clean"]["views"]["raw"]["pred"]
    results = {}
    for i, route in enumerate(info["routes"]):
        pack = get(i)
        obs = pilot(pur, pack, z, info, i)
        _, views, parts = comparison(pack, z, obs, info["sigma_top"])
        record = {}
        for name, (u, d) in parts.items():
            bare = u.clamp(0, 1)
            final = views[name + "_new"]
            left = early(net, bare)
            right = early(net, final)
            rows = {key: measure(net, h, true_early, true_late, y) for key, h in variants(left, right)}
            for side, suffix in (("000", "_bare"), ("111", "_new")):
                k = name + suffix
                assert rows[side]["pred"] == scores[route]["views"][k]["pred"]
                torch.testing.assert_close(
                    torch.tensor(rows[side]["deep"]),
                    torch.tensor(scores[route]["features"][k]["late_pooled"]),
                    atol=2.0e-6,
                    rtol=0.0,
                )
            for tag, b in dict(images(u, d, noise), **{"000": bare, "111": final}).items():
                if tag not in rows:
                    rows[tag] = measure(net, early(net, b), true_early, true_late, y)
                rows[tag]["other"] = {
                    reader: torch.cat([model(piece).argmax(1) for piece in b.split(c.BATCH)]).tolist()
                    for reader, model in readers.items()
                }
                rows[tag]["rmse"] = (255 * m.rms(b - x).flatten()).tolist()
                rows[tag]["step"] = (255 * m.rms(b - bare).flatten()).tolist()
            record[name] = rows
        results[route] = record
        print(case, route, "spatial / statistics interventions checked", flush=True)
    obj = dict(images=info["images"], field=info["field"], independent=meta, eps=EPS, results=results)
    (DOC / f"{case}_swap.json.gz").write_bytes(
        gzip.compress(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0)
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            run(case)
