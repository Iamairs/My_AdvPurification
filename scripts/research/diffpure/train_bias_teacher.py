"""Learn what a frozen DDIM purifier leaves behind, with a matched input-target control."""

import argparse, json, time
import torch
from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.bias import Bias, box, synthetic


@torch.no_grad()
def paired_difference(pur, x, y, noise):
    # Drop identity pairs from the expensive teacher call, their target is exactly zero.
    changed = (x != y).flatten(1).any(1)
    if not changed.any():
        return torch.zeros_like(x)
    inp = torch.cat((x[changed], y[changed]))
    shared = noise[changed].repeat(2, 1, 1, 1)
    t = torch.full((len(inp),), 119, device=x.device, dtype=torch.long)
    state = pur.process.q_sample(2 * inp - 1, t, noise=shared)
    clean, adv = ((pur._reverse(state) + 1) * 0.5).clamp(0, 1).chunk(2)
    out = torch.zeros_like(x)
    out[changed] = adv - clean
    return box(out, 9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    seed = 20261220
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    data = make_dataset(c, "train")
    assert (
        len(data) == 2334 and data.manifest_sha256 == c["resources"]["manifest_sha256"]
    )
    images = torch.stack([a[0] for a in data]).to(dev)
    model, process, info = load_diffusion(c, dev)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(c["purification"], sampler="ddim", sampling_steps=5, ddim_eta=0.0)
    pur = DiffusionPurifier(model, process, c["diffusion"]["model"], sampling).eval()
    assert (
        pur.noise_steps == 120
        and pur.nfe == 5
        and not any(p.requires_grad for p in model.parameters())
    )
    out = root / "spatial" / f"teacher_{args.steps}"
    out.mkdir(exist_ok=args.resume)
    nets = torch.nn.ModuleDict(
        {name: Bias(False) for name in ["input_field", "output_field"]}
    ).to(dev)
    nets["output_field"].load_state_dict(nets["input_field"].state_dict())
    opt = torch.optim.AdamW(nets.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0002)
    protocol = dict(
        seed=seed,
        teacher=info["sha256"],
        train=data.content_sha256,
        steps=args.steps,
        batch=8,
        sampling=sampling,
    )
    torch.manual_seed(seed)
    first = 0
    last = out / "last.pt"
    if args.resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["protocol"] == protocol
        nets.load_state_dict(ck["nets"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first = ck["step"]
        torch.cuda.set_rng_state(ck["rng"])
    else:
        (out / "protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf8"
        )
    start = time.perf_counter()
    stats = []
    for i in range(first, args.steps):
        x = images[torch.randint(len(images), (8,), device=dev)]
        y = synthetic(x, i)
        target = paired_difference(pur, x, y, torch.randn_like(x))
        raw = box(y - x, 9)
        losses = torch.stack(
            [
                (((net(y) - label) * 255) ** 2).mean()
                for net, label in zip(nets.values(), [raw, target])
            ]
        )
        if not torch.isfinite(losses).all():
            raise FloatingPointError(i)
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        opt.step()
        sched.step()
        stats.append(
            torch.cat(
                [
                    losses.detach(),
                    torch.stack(
                        [(raw * 255).square().mean(), (target * 255).square().mean()]
                    ),
                ]
            )
        )
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == args.steps:
            row = dict(
                step=i + 1,
                seconds=round(time.perf_counter() - start, 1),
                since_step=first,
                mse_input_output_and_zero=torch.stack(stats).mean(0).tolist(),
            )
            stats.clear()
            with (out / "log.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(row), file=log)
            print(row, flush=True)
            ck = dict(
                protocol=protocol,
                nets=nets.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                step=i + 1,
                rng=torch.cuda.get_rng_state(),
            )
            torch.save(ck, out / "next.pt")
            (out / "next.pt").replace(last)
            if (i + 1) % 500 == 0 or i + 1 == args.steps:
                torch.save(nets.state_dict(), out / f"net_{i+1}.pt")


if __name__ == "__main__":
    main()
