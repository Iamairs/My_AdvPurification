import argparse, json, csv
import torch
from advpur.common.config import ROOT
from advpur.common.models import diffusion
from advpur.common.models.classifier import load_classifier
from advpur.methods.diffpure.sde import SDEPurifier


def energy(x):
    return x.flatten(1).square().sum(1)


def parts(gap):
    freq = torch.fft.fftfreq(128, device=gap.device)
    rad = (freq[:, None] ** 2 + freq[None, :] ** 2).sqrt()
    fft = torch.fft.fft2(gap)
    for k in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
        yield f"long_{round(1/k)}", torch.fft.ifft2(fft * (rad <= k)).real
    for size in (32, 64, 96):
        block = torch.zeros_like(gap)
        start = (128 - size) // 2
        block[:, :, start : start + size, start : start + size] = 1
        yield f"center_{size}", gap * block


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    root = ROOT / p.parse_args().trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    c = meta["config"]
    dev = torch.device("cuda")
    torch.set_num_threads(3)
    clf, ci = load_classifier(
        c["paths"]["base_classifier"], dev, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    clf.eval()
    model, _, info = diffusion.load_diffusion(c, dev)
    assert info["sha256"] == meta["checkpoint"]
    pur = SDEPurifier(model, c["diffusion"]["model"], c["purification"]).eval()
    assert pur.noise_steps == 120
    aa = pur.rev_vpsde.alphas_cumprod.to(dev)
    gen = torch.Generator(device=dev).manual_seed(meta["seed"])
    rows = []
    for start in range(0, 100, 10):
        clean, adv = [
            torch.load(
                root / f"{start:03}_{k}.pt", map_location="cpu", weights_only=True
            )
            for k in ["clean", "pgd"]
        ]
        ids = meta["samples"][start : start + 10]
        assert ids == list(clean["ids"]) == list(adv["ids"])
        labels = torch.tensor(
            [meta["classes"].index(k.split("/")[1]) for k in ids], device=dev
        )
        x = clean["frames"][0].to(dev)
        delta = adv["frames"][0].to(dev) - x
        success = adv["logits"][-1].argmax(1).to(dev) == labels

        def evaluate(img):
            return (clf(img).argmax(1) == labels).int()

        def record(stage, test, **kwargs):
            for i in range(len(ids)):
                rows.append(
                    dict(
                        sample=ids[i],
                        success=int(success[i]),
                        stage=stage,
                        test=test,
                        **{k: v[i].item() for k, v in kwargs.items()},
                    )
                )

        for label, t in [("input", 0), ("first", 1), ("final", -1)]:
            base = clean["frames"][t].to(dev)
            end = adv["frames"][t].to(dev)
            gap = end - base
            if t == -1:
                assert torch.equal(evaluate(end).bool(), success)
            for key, part in parts(gap):
                record(
                    label,
                    key,
                    fraction=energy(part) / energy(gap),
                    only=evaluate(base + part),
                    removed=evaluate(end - part),
                )
        noise = torch.randn(x.shape, device=dev, generator=gen)
        a = aa[119].sqrt()
        b = (1 - aa[119]).sqrt()
        scale = (1 - aa[120]).sqrt() / (2 * a)

        def query(img):
            return model(
                (img * 2 - 1) * a + noise * b,
                torch.full((10,), 120, device=dev, dtype=torch.long),
            )[:, :1]

        u = query(x)
        for dy, dx in [(0, 0), (0, 1), (1, 0), (2, 2), (8, 8), (32, 32), (64, 64)]:
            shift = delta.roll((dy, dx), (-2, -1))
            inp = (x + shift).clamp(0, 1)
            change = inp - x
            resp = (query(inp) - u) * scale
            record(
                "shift",
                f"{dy}_{dx}",
                clipped=(change - shift).abs().gt(1e-6).float().flatten(1).mean(1),
                projection=(change * resp).flatten(1).sum(1) / energy(change),
                correct=evaluate(inp),
                rel_error=(energy(change - shift) / energy(delta)).sqrt(),
            )
        print(start + 10, flush=True)
    out = root / "spatial"
    out.mkdir(exist_ok=True)
    for name, stages in [("split", ["input", "first", "final"]), ("shift", ["shift"])]:
        records = [r for r in rows if r["stage"] in stages]
        with (out / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
