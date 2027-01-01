"""Check inference and input gradients on the actual frozen U-Net."""

from mechanism_score import (
    load,
    setup,
    ds,
    m,
    torch,
    SEEDS,
    DOC,
    BATCH,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
    c,
)


def check(device):
    info, get = load(SEEDS[0], device)
    _, pur, sha = setup(device)
    assert sha == info["network"]["direct75_120"]
    v = get(1)
    raw = v["raw"]
    z = ds.mp.field(raw, info["seed"], device).to(device)
    ref = c.views(v, info["schedule"][2])
    ref["bounded"] = m.bounded(v)
    results = {}
    for method in ("end_one", "shrink", "bounded", "candidate"):
        with torch.no_grad():
            out = m.reconstruct(pur, raw[:BATCH], z[:BATCH], method)
            expected = ref[method][:BATCH]
            torch.testing.assert_close(out, expected, rtol=0, atol=2.0e-6)
        a = raw[:1].clone().requires_grad_()
        y = m.reconstruct(pur, a, z[:1], method)
        grad = torch.autograd.grad(y.square().mean(), a)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
        results[method] = dict(
            batch=BATCH, max_abs=float((out - expected).abs().max()), gradient_norm=float(grad.norm())
        )
        print(method, results[method], flush=True)
    atomic_json(DOC / "interfaces.json", results)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(SEEDS[0])
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        check(ds.cp.only_device())
