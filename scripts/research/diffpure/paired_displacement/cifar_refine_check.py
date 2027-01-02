"""Replay a real batch and verify the full differentiable implementation on one input."""

from cifar_refine_score import prepare, pilot, deployed, f, c, ds, DOC, torch, PROPOSED
from summarize import read


def check(device):
    info, get, pur, net, z = prepare("new", device)
    old, scores = read(DOC / "new.json.gz")
    assert old["images"] == info["images"] and old["network"] == info["network"]
    key = info["routes"][1]
    pack = get(1)
    x = pack["raw"]
    with torch.no_grad():
        obs = pilot(pur, pack, z, info, 1)
        _, expected, _ = deployed(pack, z, obs, info["sigma_top"])
    results = verify(pur, net, x, z, expected, scores[key]["views"], f.purify, "_new")
    c.atomic_json(DOC / "smoke.json", dict(id=info["ids"][0], route=key, results=results))


def verify(pur, net, x, z, expected, rows, purify, suffix):
    results = {}
    for name in PROPOSED:
        with torch.no_grad():
            b = purify(pur, x[:100], name, z[:100])
            ref = expected[name + suffix][:100]
            torch.testing.assert_close(b, ref, rtol=0.0, atol=2.0e-6)
            fixed = purify(pur, x[:1], name, z[:1])
            diff = float((fixed - b[:1]).abs().max())
            assert diff < 1 / 255
            pred = int(net(fixed).argmax(1))
            assert pred == rows[name + suffix]["pred"][0]
            flip = purify(pur, x[:1], name, -z[:1])
            torch.testing.assert_close(fixed, flip, rtol=0.0, atol=1.0e-6)
        a = x[:1].detach().requires_grad_()
        out = purify(pur, a, name, z[:1])
        torch.testing.assert_close(out, fixed, rtol=0.0, atol=1.0e-6)
        grad = torch.autograd.grad(net(out).square().mean(), a)[0]
        assert grad.isfinite().all() and grad.norm() > 0
        results[name] = dict(
            batch_gap=float((b - ref).abs().max()),
            single_gap=diff,
            pred=pred,
            swap_gap=float((fixed - flip).abs().max()),
            grad_gap=float((out.detach() - fixed).abs().max()),
            grad_norm=float(grad.norm()),
        )
        print(name, results[name], flush=True)
    return results


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(301010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        check(ds.cp.only_device())
