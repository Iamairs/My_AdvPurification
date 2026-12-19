"""One paired realization per image, native DiffPure. Set PYTHONPATH=src."""

import argparse, json, time, csv, random
from pathlib import Path
import torch
from advpur.common.config import load_config, ROOT
from advpur.common.artifacts import file_hash
from advpur.common.data import make_dataset
from advpur.common.models import diffusion
from advpur.common.models.classifier import load_classifier
from advpur.methods.diffpure.sde import SDEPurifier
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mstar", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = ROOT / args.out
    p = ROOT / args.checkpoint
    c = load_config(
        "configs/experiments/diffpure/mstar_asc_sde_eval.yaml",
        [
            "paths.mstar=" + (ROOT / args.mstar).as_posix(),
            "diffusion.checkpoint=" + p.as_posix(),
        ],
    )
    torch.set_num_threads(3)
    d = torch.device("cuda")
    data = make_dataset(c, "test")
    cl, info = load_classifier(
        c["paths"]["base_classifier"], d, expected_classes=data.classes
    )
    cl.eval()
    case = next(q for q in c["attacks"] if q["algorithm"] == "pgd")
    a = MstarStandardAttackInputs(
        c["evaluation"]["standard_mstar_attack_run"], data, [case], info
    )
    m, _, i = diffusion.load_diffusion(c, d)
    pur = SDEPurifier(m, c["diffusion"]["model"], c["purification"]).eval()
    assert pur.nfe == 120 and not pur.rand_t and pur.output_correction is None
    seed = 20261114
    gen = torch.Generator(device=d).manual_seed(seed)
    order = list(range(len(data)))
    random.Random(seed).shuffle(order)
    groups = [[] for _ in data.classes]
    for start in range(0, len(data), 32):
        samples = [data[j] for j in order[start : start + 32]]
        x, y, k = zip(*samples)
        x = torch.stack(x).to(d)
        y = torch.tensor(y, device=d)
        adv = a.batch(case["name"], x, y, k)
        ok = (cl(x).argmax(1) == y) & (cl(adv).argmax(1) != y)
        for j in ok.nonzero().flatten().tolist():
            g = groups[int(y[j])]
            if len(g) < 10:
                g.append((x[j], adv[j], int(y[j]), k[j]))
        if min(map(len, groups)) == 10:
            break
    assert len(groups) == 10 and all(len(g) == 10 for g in groups)
    selected = [g[j] for j in range(10) for g in groups]
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        seed=seed,
        batch=10,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        config=c,
        checkpoint=file_hash(p),
        model=i,
        cache=a.provenance,
        classes=data.classes,
        samples=[r[-1] for r in selected],
    )
    (out / "metadata.json").write_text(
        json.dumps(meta, default=str, indent=2), encoding="utf8"
    )
    print("Ready", meta["checkpoint"], i, flush=True)
    start = time.perf_counter()
    with (out / "trace.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "sample",
                "label",
                "input",
                "step",
                "model_t",
                "pred",
                "p_true",
                "confidence",
            ]
        )
        for first in range(0, 100, 10):
            x, v, y, ids = zip(*selected[first : first + 10])
            noise = torch.randn((10, *x[0].shape), device=d, generator=gen)
            for name, imgs in [("clean", x), ("pgd", v)]:
                states = []

                def record(module, inputs, output):
                    state, t = inputs[:2]
                    states.append((state, t, output[:, :1]))

                h = m.register_forward_hook(record)
                b = torch.stack(imgs)
                try:
                    z = pur(b, noise=noise, brownian_entropy=seed + first)
                finally:
                    h.remove()
                # torchsde may call the drift once at t0 to check its contract.
                assert len(states) in (120, 121), len(states)
                if len(states) == 121:
                    assert torch.equal(states[0][0], states[1][0])
                    states.pop(0)
                ticks = torch.stack([s[1] for s in states])
                assert (ticks[:, 0:1] == ticks).all() and (
                    ticks[1:] <= ticks[:-1]
                ).all()
                alpha = pur.rev_vpsde.alphas_cumprod.to(d)[ticks][
                    :, :, None, None, None
                ]
                est = (
                    torch.stack([s[0] for s in states])
                    - (1 - alpha).sqrt() * torch.stack([s[2] for s in states])
                ) / alpha.sqrt()
                frames = torch.cat([b[None], (est + 1) / 2, z[None]])
                assert torch.isfinite(frames).all()
                features = []
                hook = cl.backbone.avgpool.register_forward_hook(
                    lambda mod, args, res: features.append(res.flatten(1))
                )
                logits = torch.cat(
                    [cl(part) for part in frames.flatten(0, 1).split(20)]
                ).reshape(len(frames), 10, -1)
                hook.remove()
                assert torch.isfinite(logits).all()
                prob = logits.softmax(-1).cpu()
                pred = prob.argmax(-1)
                assert ((pred[0] == torch.tensor(y)) == (name == "clean")).all()
                times = [-1] + ticks[:, 0].tolist() + [-1]
                for step, t in enumerate(times):
                    for j, key in enumerate(ids):
                        w.writerow(
                            [
                                key,
                                y[j],
                                name,
                                step,
                                t,
                                int(pred[step, j]),
                                float(prob[step, j, y[j]]),
                                float(prob[step, j].max()),
                            ]
                        )
                f.flush()
                torch.save(
                    dict(
                        ids=ids,
                        frames=frames.cpu(),
                        logits=logits.cpu(),
                        features=torch.cat(features).reshape(len(frames), 10, -1).cpu(),
                    ),
                    out / f"{first:03}_{name}.pt",
                )
            print(
                first + 10,
                "pairs",
                round(time.perf_counter() - start, 1),
                "seconds",
                torch.cuda.max_memory_allocated() / 2**20,
                "MiB",
                flush=True,
            )


if __name__ == "__main__":
    main()
