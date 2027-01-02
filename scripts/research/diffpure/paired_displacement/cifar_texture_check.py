"""Smoke only: differentiable end-to-end replay, one real image."""

from cifar_texture_run import (
    ds,
    rgb,
    DOC,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from summarize import read


def check(device):
    cfg, make, net, meta = ds.prepare("cifar10", device)
    info, pack = read(DOC / "main.json.gz")
    assert meta == info["network"]
    part, data, _ = ds.take_cifar(cfg, net, device, 0)
    z = ds.mp.field(part.clean, info["seed"], device)[:1].to(device)
    key = info["routes"][1]
    pur = make(info["level"])
    x = data[key][:1].to(device).requires_grad_()
    results = {}
    for method in ("variance", "adaptive", "middle"):
        with torch.no_grad():
            fixed = rgb.purify(pur, x, z=z, method=method)
            pred = int(net(fixed).argmax(1).item())
            assert pred == pack[key]["views"][method]["pred"][0]
        out = rgb.purify(pur, x, z=z, method=method)
        torch.testing.assert_close(out, fixed, rtol=0, atol=1.0e-6)
        grad = torch.autograd.grad(net(out).square().mean(), x)[0]
        assert grad.isfinite().all() and grad.norm() > 0
        results[method] = dict(
            pred=pred, grad_norm=float(grad.norm()), max_gap=float((out.detach() - fixed).abs().max())
        )
        print(method, results[method], flush=True)
    atomic_json(DOC / "smoke.json", dict(id=part.ids[0], route=key, results=results))


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(101010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        check(ds.cp.only_device())
