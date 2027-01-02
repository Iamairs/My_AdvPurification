"""Check a fixed, weak sharpening on the previously scored pairs. No new trajectories."""

import sys
import json
import torch
from cifar_refine_collect import SPECS as ONE
from cifar_align_collect import SPECS as TWO
from cifar_channels_collect import SPECS as THREE
from cifar_luma_score import prepare, comparison, pilot, read, ds, f, cr, record, response, lm, c
from cifar_luma_archive import write_scores, read_scores
from cifar_luma_stability import DOC, PREVIOUS, CASES, FOLDERS

SPECS = {**ONE, **TWO, **THREE}


def sharpen(x, reference, shuffle=False):
    d = lm.matched_edge(reference, torch.full_like(reference, 1 / 255))
    if shuffle:
        d = d.roll((16, 16), (2, 3))
    return (x + d).clamp(0, 1)


def generate(pur, pack, z, obs, sigma):
    def predict(q):
        return torch.cat([f.observe(pur, piece) for piece in q.split(c.BATCH)])

    _, views, _ = comparison(pack, z, obs, sigma)
    b = obs["anchor"]
    r = views["mean"]
    out = dict(raw=pack["raw"], mean=r, anchor=b, mean_sharp=sharpen(r, r), anchor_sharp=sharpen(b, b))
    for k in f.METHODS:
        q = views[k + "_new"]
        y = lm.local.align(q, b, predict(q))
        plain = y + 0.5 * (b - y)
        for tag, x in dict(
            plain=plain,
            plain_sharp=sharpen(plain, b),
            own=sharpen(plain, plain),
            moved=sharpen(plain, b, True),
            fix=y,
            new=q,
        ).items():
            out[k + "_" + tag] = x
    return out


@torch.no_grad()
def score(case):
    if case not in CASES:
        raise ValueError(case)
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare(case, device, specs=SPECS)
    old, ref = read(FOLDERS[CASES[case]] / f"{case}.json.gz")
    for k in ("images", "routes", "labels", "ids", "network", "field", "schedule"):
        assert old[k] == info[k]
    assert old["extra_readers"] == json.loads(json.dumps(info["extra_readers"]))
    if CASES[case] == 3:
        _, extra = read_scores(PREVIOUS / f"{case}.npz")
    nets = dict(resnet18=net, **{name: cr.load(name, device) for name in cr.FILES})
    y = torch.tensor(info["labels"], device=device)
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
        for name, value in views.items():
            row = record(value, x, nets, y, True)
            row.pop("local_std")
            if i:
                row.update(response(value, clean[name], pack["raw"] - x))
            prior = ref[route]["views"]
            if name in prior:
                check = prior[name]
            elif CASES[case] == 3 and name.endswith("_plain_sharp"):
                check = extra[route]["views"][name]
            else:
                check = None
            if check is not None:
                assert row["pred"] == check["pred"] and row["other"] == check["other"]
                torch.testing.assert_close(
                    torch.tensor(row["rmse"]), torch.tensor(check["rmse"]), atol=2.0e-6, rtol=0.0
                )
            rows[name] = row
        results[route] = dict(views=rows)
        print(case, route, "matched previous outputs", flush=True)
    DOC.mkdir(parents=True, exist_ok=True)
    c.atomic_json(
        DOC / f"{case}.json", dict(info, sharpen=dict(rms=1 / 255, shift=[16, 16], source=CASES[case]))
    )
    write_scores(DOC / f"{case}.npz", results)


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        for case in sys.argv[1:] or CASES:
            score(case)
