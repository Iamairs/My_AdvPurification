"""Run after paired_trace.py. Offline diagnostic using privileged pairs only."""

import argparse, csv, json
from pathlib import Path
import torch
from advpur.common.config import ROOT
from advpur.common.models import diffusion
from advpur.common.models.classifier import load_classifier
from advpur.methods.diffpure.sde import SDEPurifier


def metrics(delta, response):
    d = delta.flatten(1).double()
    v = response.flatten(1).double()
    norm = d.norm(dim=1)
    along = (d * v).sum(1) / norm.square()
    orth = (v - d * along[:, None]).norm(dim=1) / norm
    remain = (d - v).norm(dim=1) / norm
    torch.testing.assert_close(remain.square(), (1 - along).square() + orth.square())
    return dict(
        cosine=torch.nn.functional.cosine_similarity(d, v),
        relative_norm=v.norm(dim=1) / norm,
        projection=along,
        orthogonal=orth,
        remaining=remain,
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    root = ROOT / args.trace
    out = root / "noise_response"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    if args.checkpoint:
        c["diffusion"]["checkpoint"] = str(ROOT / args.checkpoint)
    d = torch.device("cuda")
    torch.set_num_threads(2)
    model, _, info = diffusion.load_diffusion(c, d)
    assert meta["checkpoint"] == info["sha256"]
    clf, ci = load_classifier(
        c["paths"]["base_classifier"], d, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    clf.eval()
    pur = SDEPurifier(model, c["diffusion"]["model"], c["purification"]).eval()
    assert pur.noise_steps == 120 and meta["batch"] == 10
    alphas = pur.rev_vpsde.alphas_cumprod.to(d)
    gen = torch.Generator(device=d).manual_seed(meta["seed"])
    shuffle = torch.Generator().manual_seed(20261114)
    rows = []
    maps = []
    for start in range(0, 100, 10):
        clean, adv = [
            torch.load(
                root / f"{start:03}_{name}.pt", map_location="cpu", weights_only=True
            )
            for name in ("clean", "pgd")
        ]
        keys = meta["samples"][start : start + 10]
        assert list(clean["ids"]) == list(adv["ids"]) == keys
        x = clean["frames"][0].to(d)
        v = adv["frames"][0].to(d)
        delta = v - x
        assert delta.abs().max() <= 8 / 255 + 2e-6
        labels = torch.tensor(
            [meta["classes"].index(k.split("/")[1]) for k in keys], device=d
        )
        win = adv["logits"].argmax(-1).to(d) == labels
        assert not win[0].any()
        group = [
            (
                "success"
                if win[-1, j]
                else ("transient" if win[1:-1, j].any() else "never")
            )
            for j in range(10)
        ]
        noise = torch.randn(x.shape, device=d, generator=gen)
        for t in [120, 100, 80, 60, 40, 20, 10, 1]:
            # Native VP-SDE adds noise at cumulative index t-1, calls network at index t.
            a = alphas[t - 1].sqrt()
            b = (1 - alphas[t - 1]).sqrt()
            tick = torch.full((10,), t, device=d, dtype=torch.long)

            def predict(img):
                state = (img * 2 - 1) * a + noise * b
                eps = model(state, tick)[:, :1]
                estimate = (
                    (state - (1 - alphas[t]).sqrt() * eps) / alphas[t].sqrt() + 1
                ) / 2
                return eps, estimate

            u, uc = predict(x)
            w, wc = predict(v)
            response = (w - u) * (1 - alphas[t]).sqrt() / (2 * a)
            torch.testing.assert_close(
                wc - uc, (delta - response) * a / alphas[t].sqrt(), atol=1e-6, rtol=1e-5
            )
            stat = metrics(delta, response)
            if t == 120:
                for z, saved in [(uc, clean), (wc, adv)]:
                    torch.testing.assert_close(
                        z.cpu(), saved["frames"][1], rtol=0, atol=1e-6
                    )
                # Preserve pixel values and perturbation histogram within equal-intensity groups.
                permuted = []
                for image, attack in zip(x.cpu().flatten(1), delta.cpu().flatten(1)):
                    idx = image.argsort(stable=True)
                    rp = torch.randperm(image.numel(), generator=shuffle)
                    src = rp[image[rp].argsort(stable=True)]
                    assert torch.equal(image[src], image[idx])
                    sh = attack.clone()
                    sh[idx] = attack[src]
                    permuted.append(sh)
                sh = torch.stack(permuted).to(d).view_as(x)
                assert (x + sh).min() >= -1e-6 and (x + sh).max() <= 1 + 1e-6
                eps_sh, _ = predict(x + sh)
                for key, value in metrics(
                    sh, (eps_sh - u) * (1 - alphas[t]).sqrt() / (2 * a)
                ).items():
                    stat["shuffle_" + key] = value
                stat["shuffle_changed"] = (sh != delta).flatten(1).float().mean(1)
                stat["shuffle_input_correct"] = (clf(x + sh).argmax(1) == labels).int()
                maps.append(torch.cat((x, delta, response, delta - response), 1).cpu())
                # Offline only: split FINAL output difference along original PGD direction.
                base = clean["frames"][-1].to(d)
                end = adv["frames"][-1].to(d)
                gap = end - base
                coeff = (gap * delta).sum((1, 2, 3)) / delta.square().sum((1, 2, 3))
                par = coeff[:, None, None, None] * delta
                for key, img in [
                    ("clean_end", base),
                    ("pgd_end", end),
                    ("parallel_only", base + par),
                    ("orthogonal_only", end - par),
                ]:
                    stat[key] = (clf(img).argmax(-1) == labels).int()
                assert torch.equal(stat["pgd_end"].bool(), win[-1])
                stat["final_projection"] = coeff
            values = {k: r.tolist() for k, r in stat.items()}
            for j, key in enumerate(keys):
                rows.append(
                    dict(
                        sample=key,
                        group=group[j],
                        level=t,
                        **{k: r[j] for k, r in values.items()},
                    )
                )
        print(start + 10, flush=True)
    out.mkdir(exist_ok=True)
    with (out / "response.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(torch.cat(maps), out / "first_maps.pt")


if __name__ == "__main__":
    main()
