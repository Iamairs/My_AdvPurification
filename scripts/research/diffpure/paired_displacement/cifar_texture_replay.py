"""Real single-image smoke. Replay without the cached trajectory and check input gradients."""

from cifar_texture_collect import (
    ds,
    torch,
    load,
    DOC,
    seed_everything,
    evaluation_arithmetic,
    sdpa_kernel,
    SDPBackend,
    atomic_json,
)
from cifar_texture_screen import tr
from summarize import read


def check(device):
    info, get = load("hold", device)
    _, make, net, meta = ds.prepare("cifar10", device)
    archived, scores = read(DOC / "hold.json.gz")
    assert meta == info["network"] and info == archived
    key = info["routes"][1]
    z = ds.mp.field(get(0)["raw"].cpu(), info["seed"], device)[: info["batch"]].to(device)
    batch = get(1)
    x = batch["raw"][:1].detach().requires_grad_()
    pur = make(info["level"])
    with torch.no_grad():
        cached = tr.candidate(batch)[:1]
        full = tr.purify(pur, batch["raw"][: len(z)], z)
        torch.testing.assert_close(full, tr.candidate(batch)[: len(z)], rtol=0, atol=1.0e-6)
        batch_gap = float((full - tr.candidate(batch)[: len(z)]).abs().max())
        z = z[:1]
        ref = tr.purify(pur, x, z)
        gap = float((cached - ref).abs().max())
        pred = int(net(ref).argmax(1))
        assert pred == scores[key]["views"]["candidate"]["pred"][0]
    out = tr.purify(pur, x, z)
    torch.testing.assert_close(out, ref, rtol=0, atol=1.0e-6)
    assert gap < 1 / 255
    grad = torch.autograd.grad(net(out).square().mean(), x)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    row = dict(
        id=info["ids"][0],
        route=key,
        pred=pred,
        grad_norm=float(grad.norm()),
        same_batch_gap=batch_gap,
        single_vs_batch_gap=gap,
        grad_replay_gap=float((out.detach() - ref).abs().max()),
    )
    print(row, flush=True)
    atomic_json(DOC / "smoke.json", row)


if __name__ == "__main__":
    torch.set_num_threads(3)
    seed_everything(201010)
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        check(ds.cp.only_device())
