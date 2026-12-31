"""Validation-only analysis of the distribution shift seen by a noisy-state guide."""
from __future__ import annotations

import math

import torch

from .reference import gaussian
from .report import write_csv
from .resources import RECORDS, auxiliary, development, res
from .sampling import prior


def mean_clipped_normal(mu, sigma):
    """Analytic expectation of clip(mu + sigma Z, 0, 1), Z ~ N(0, 1)."""
    if sigma <= 0:
        raise ValueError("Positive noise standard deviation required")
    a, b = -mu/sigma, (1-mu)/sigma
    def pdf(t):
        return torch.exp(-.5*t.square())/math.sqrt(2*math.pi)
    return mu*(torch.special.ndtr(b)-torch.special.ndtr(a))+sigma*(pdf(a)-pdf(b))+torch.special.ndtr(-b)


@torch.no_grad()
def run(cfg):
    data = development(cfg)
    reader, _ = res.frozen_reader(cfg, data, "cpu")
    guide, _ = auxiliary(cfg, data, "cpu")
    net, process, _ = prior(cfg, "cpu")
    del net
    val = data["val"]
    x, y = val.clean, val.labels
    if val.fingerprint["classes"][8] != "ZIL131":
        raise ValueError("Unexpected class order")
    results = []
    def evaluate(name, level, images, draw):
        for tag, model in (("ordinary", reader), ("trades", guide)):
            logits = torch.cat([model(z) for z in images.split(32)])
            q, pred = logits.softmax(1).max(1)
            hist = torch.bincount(pred, minlength=10)
            results.append(dict(model=tag, level=level, condition=name, draw=draw, n=len(y),
                                hits=int((pred == y).sum()), mode=int(hist.argmax()), mode_count=int(hist.max()),
                                zil131=int(hist[8]), confidence=float(q.mean()),
                                wrong_confident=int(((pred != y) & (q > .9)).sum()),
                                image_mean=float(images.mean()), image_std=float(images.std()),
                                rmse255=float((images-x).square().flatten(1).mean(1).sqrt().mean()*255)))
    evaluate("clean", 0, x, 0)
    for t in (1, 5, 10, 20, 35, 50, 70):
        a = float(process.sqrt_alphas_cumprod[t-1])
        sigma = float(process.sqrt_one_minus_alphas_cumprod[t-1])*.5
        mu = (a*(2*x-1)+1)*.5
        expected = mean_clipped_normal(mu, sigma)
        evaluate("attenuation", t, mu, 0)
        evaluate("conditional_mean", t, expected, 0)
        for i in range(4):
            noise = gaussian(x.shape, 91270+i, x)
            z = (mu+sigma*noise).clamp(0, 1)
            evaluate("noisy", t, z, i)
        print("validation", t, "ordinary/trades", results[-2]["hits"], results[-1]["hits"],
              "ZIL131", results[-2]["zil131"], results[-1]["zil131"], flush=True)
    write_csv(RECORDS/"noisy_state.csv", results)
