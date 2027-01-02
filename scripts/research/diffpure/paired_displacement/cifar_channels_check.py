"""Replay and differentiate the three complete locally aligned paths."""

from cifar_channels_score import c, SPECS, DOC, prepare, pilot, generate, read, ds, ch, torch
from cifar_refine_check import verify


def check(device):
    info, get, pur, net, z = prepare("colour", device, specs=SPECS)
    old, scores = read(DOC / "colour.json.gz")
    assert old["field"] == info["field"]
    assert old["images"] == info["images"] and old["network"] == info["network"]
    key = info["routes"][1]
    pack = get(1)
    with torch.no_grad():
        obs = pilot(pur, pack, z, info, 1)
        expected = generate(pur, pack, z, obs, info["sigma_top"])
    results = verify(pur, net, pack["raw"], z, expected, scores[key]["views"], ch.purify, "_split")
    c.atomic_json(DOC / "smoke.json", dict(id=info["ids"][0], route=key, results=results))


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        check(ds.cp.only_device())
