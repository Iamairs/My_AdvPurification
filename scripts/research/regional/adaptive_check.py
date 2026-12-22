"""Real input gradients and legacy replay. No attack generation."""

import torch
from adaptive_compare import allocation
from adaptive_protocol import evidence, read
from adaptive_screen import get_prior, setup, validation
from adaptive_select import noise, noise_stream
from study import record
from train import config

from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import AdaptivePurifier, priorities
from advpur.research.regional.routing import regional_ddim


def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    classifiers, views, _, ids, _ = validation(cfg)
    clf = classifiers["target"]
    bank, hashes = evidence(cfg)
    lock = read(root / "selection.json")
    if hashes != lock["model_hashes"]:
        raise ValueError("Different inference models")
    pur = get_prior(cfg, lock["model"])
    x = ((views["clean"][:1] + views["pgd10"][:1]) / 2).cuda().requires_grad_()
    draws = noise(x, noise_stream(9441), lock["grid"])
    report = {"id": ids[0], "input": "half", "seed": 9441}
    with torch.no_grad():
        gates, loc = bank(x)
        fields = priorities(x, clf, loc)
        w = fields["attention"]
        z = sample(pur, x, 180 + 60 * w, s["grid"], draws, 0)
        old = regional_ddim(pur, x, draws[0], w)
        torch.testing.assert_close(z, old, rtol=0, atol=0)
        report["legacy_max_abs"] = float((z - old).abs().max())
    for layout in ["uniform", "attention", "joint"]:
        defense = AdaptivePurifier(
            pur,
            clf,
            bank,
            lock["grid"],
            lock["eta"],
            lock["high"],
            lock["gate"],
            layout,
        ).eval()
        z, maps = defense(x, draws, return_maps=True)
        with torch.no_grad():
            t, g = allocation(layout, lock, gates, fields)
            ref = sample(pur, x, t, lock["grid"], draws, lock["eta"])
            torch.testing.assert_close(z, ref)
            torch.testing.assert_close(maps["gate"], g)
        metrics = {}
        for name, metric in [
            ("time", maps["T"].square().mean()),
            ("logits", clf(z).square().mean()),
        ]:
            grad = torch.autograd.grad(metric, x, retain_graph=name == "time")[0]
            if not grad.isfinite().all() or grad.norm() <= 0:
                raise ValueError("Missing or nonfinite input gradient")
            metrics[name] = grad.norm().item()
        report[layout] = metrics
    print(report)
    record(root / "gradients.json", report)


if __name__ == "__main__":
    main()
