"""One real backward pass per model. This does not evaluate adaptive robustness."""

from observe import (
    ds,
    model,
    torch,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)


def check(dataset, level, device, mode):
    cfg, make, reader, _ = ds.prepare(dataset, device)
    fixed = 0.18 if dataset == "mstar" else 0.15
    net = model.PairedDDIM(make(level), mode=mode, fixed=fixed)
    a = ds.development(dataset, cfg)[1][:1].to(device).requires_grad_()
    z = torch.randn_like(a)
    w = torch.randn_like(a)
    out = net(a, z, w)
    (grad,) = torch.autograd.grad(reader(out).square().mean(), a)
    assert grad.isfinite().all() and grad.norm() > 0
    with torch.no_grad():
        _, p = model.trace(net.purifier, a, z)
        _, n = model.trace(net.purifier, a, w if mode == "independent" else -z)
        if mode == "independent":
            replay = model.transfer(a + ((p + n) / 2 - a) / (1 - fixed), p, n)
        else:
            replay = model.combine(a, p, n, z, net.sigma)
        torch.testing.assert_close(out, replay, atol=2.0e-5, rtol=1.0e-4)
    return dict(
        level=level, grad_norm=float(grad.norm()), replay_max=float((out.detach() - replay).abs().max())
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(1240)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        results = {
            k + "_" + mode: check(k, l, ds.cp.only_device(), mode)
            for k, l in [("mstar", 180), ("cifar10", 70)]
            for mode in ("projection", "independent")
        }
        print(results)
        atomic_json(ds.DOC / "gradient_smoke.json", results)
