"""Check the real 46-call image-only paths versus the controls from cached trajectories."""

from functools import partial
from cifar_luma_score import prepare, pilot, independent, generate, c, SPECS, DOC, ds, torch, lm
from cifar_refine_check import verify
from cifar_luma_archive import read_scores


def check(device):
    info, get, pur, net, z = prepare("colour", device, specs=SPECS)
    old, scores = read_scores(DOC / "colour.npz")
    assert old["field"] == info["field"]
    assert old["images"] == info["images"] and old["network"] == info["network"]
    key = info["routes"][1]
    pack = get(1)
    with torch.no_grad():
        obs = pilot(pur, pack, z, info, 1)
        noise, _ = independent(info, z)
        expected = generate(pur, pack, z, obs, noise, info["sigma_top"])
    results = verify(pur, net, pack["raw"], z, expected, scores[key]["views"], lm.purify, "_luma")
    edge = verify(
        pur,
        net,
        pack["raw"],
        z,
        expected,
        scores[key]["views"],
        partial(lm.purify, with_edge=True),
        "_blend",
    )
    sharp = verify(
        pur, net, pack["raw"], z, expected, scores[key]["views"], lm.sharpened_average, "_plain_sharp"
    )
    c.atomic_json(
        DOC / "smoke.json",
        dict(id=info["ids"][0], route=key, results=results, with_edge=edge, sharpened_average=sharp),
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        check(ds.cp.only_device())
