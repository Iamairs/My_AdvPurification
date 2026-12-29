"""Interventions on the first estimate. Paired clean images are for offline attribution only."""
from __future__ import annotations

import torch

from .. import first_controls as controls, first_geometry as fg
from . import probes as pr

PRIMARY = ("raw", "noise100", "matched100", "weak", "train_zero", "first")
EXTRA = ("blur1", "blur2", "wiener", "ddim01")
REPEAT = ("noise100", "matched100", "weak", "train_zero", "first", "ddim01")


def linear_filter(train, sigma):
    """Stationary Wiener shrinkage for observations with independent white Gaussian noise."""
    x = train.double()
    mean = x.mean()
    spectrum = torch.fft.rfft2(x-mean, norm="ortho").abs().square().mean(0)
    return mean.float(), (spectrum/(spectrum+sigma**2)).float()


def filter_image(filt, y):
    mu, multiplier = filt
    t = torch.fft.rfft2(y-mu, norm="ortho")
    return (torch.fft.irfft2(t*multiplier, s=y.shape[-2:], norm="ortho")+mu).clamp(0,1)


class Observation:
    def __init__(self, pur, gain, train, device):
        self.pur = pur
        self.low, self.high = (fg.sigma(pur.process, level) for level in (100, 180))
        self.zero = self.high/(1-gain)
        if not 0 < self.low < self.zero < self.high:
            raise ValueError("Invalid calibration")
        self.filt = tuple(v.to(device) for v in linear_filter(train, self.low))

    def render(self, stages, *, save=False):
        def batch(s, x, z):
            y = x+self.low*z
            images = dict(raw=x, noise100=y.clamp(0,1))
            extra = {}
            if any(k in stages for k in ("weak", "train_zero", "first")):
                t = torch.full((len(x),), 179, device=x.device, dtype=torch.long)
                proc = self.pur.process
                state = proc.q_sample(2*x-1, t, noise=z*(self.low/self.high))
                memo = {}
                def capture(*args, **kw):
                    out = self.pur.noise_model(*args, **kw)
                    memo["eps"] = out[:, :1]
                    return out
                def unclipped(pred):
                    memo["pre"] = (pred+1)*.5
                    return pred
                result = proc.p_mean_variance(capture, state, t, clip_denoised=True, denoised_fn=unclipped)
                pre, eps = memo["pre"], memo["eps"]
                torch.testing.assert_close(pre, y-self.high*eps, atol=1.e-6, rtol=0)
                images["first"] = ((result["pred_xstart"]+1)*.5).clamp(0,1)
                torch.testing.assert_close(pre.clamp(0,1), images["first"], atol=0, rtol=0)
                images["weak"] = (y-self.low*eps).clamp(0,1)
                images["train_zero"] = torch.lerp(y, pre, self.zero/self.high).clamp(0,1)
                if save:
                    extra = memo
            for name, level in (("matched100", 100), ("ddim01", 180)):
                if name in stages:
                    images[name] = fg.estimate(self.pur.process, self.pur.noise_model, x, z, level, level)
            for name, width in (("blur1",1), ("blur2",2)):
                if name in stages:
                    images[name] = controls.blur(x, width)
            if "wiener" in stages:
                images["wiener"] = filter_image(self.filt, y)
            return {k: images[k] for k in stages}, extra
        return batch


def norm(x):
    return x.flatten(1).double().norm(dim=1)


def projection(d, r):
    """Output gain and length ratio for nonzero inputs. Mask all zero rows on aggregation."""
    if d.shape != r.shape or len(d) == 0:
        raise ValueError("Misaligned differences")
    a, b = d.flatten(1).double(), r.flatten(1).double()
    dd = a.square().sum(1)
    good = dd > 0
    gain = (a*b).sum(1)/dd.clamp_min(1.e-30)
    ratio = b.norm(dim=1)/dd.sqrt().clamp_min(1.e-15)
    return torch.where(good,gain,0.), torch.where(good,ratio,0.)


def component(d, coef):
    return d*coef.to(d).view(-1,1,1,1)


def diagnostics(delta, clean, other, observer):
    """Separate the unclipped input response from the additional change due to clipping."""
    valid = norm(delta)>0
    result = {"nonzero": valid, "input_length": norm(delta)}
    eps_change = other["aux"]["eps"]-clean["aux"]["eps"]
    for name, scale in (("weak",observer.low), ("train_zero",observer.zero), ("first",observer.high)):
        analytic = delta-scale*eps_change
        diff = other["images"][name]-clean["images"][name]
        if name == "first":
            pre = other["aux"]["pre"]-clean["aux"]["pre"]
            torch.testing.assert_close(pre, analytic, atol=2.e-6, rtol=0)
            result["identity_error"] = (pre-analytic).abs().flatten(1).amax(1)
        else:
            pre = analytic
        result[name+"_pre_gain"], result[name+"_pre_ratio"] = projection(delta, pre)
        result[name+"_gain"], result[name+"_ratio"] = projection(delta, diff)
        result[name+"_clipping"] = norm(diff-pre)
        result[name+"_length"] = norm(diff)
    return result


def counterfactual(delta, clean_pre, other_pre):
    """All images share a transformed clean starting point. Matched displacements stay in [0,1]."""
    if not (delta.shape == clean_pre.shape == other_pre.shape):
        raise ValueError("Missing matched pair")
    base = clean_pre.clamp(0,1)
    h = other_pre-clean_pre
    parallel = component(delta, projection(delta,h)[0])
    frozen = (clean_pre+delta).clamp(0,1)
    # Norms span 16,384 pixels. Accumulate and rescale in fp64 before returning to native fp32.
    a, b = fg.equal_length(other_pre.clamp(0,1).double()-base, frozen.double()-base)
    torch.testing.assert_close(norm(a), norm(b), rtol=1.e-11, atol=1.e-12)
    return dict(frozen=frozen, orthogonal=(clean_pre+h-parallel).clamp(0,1),
                reflected=(clean_pre+h-2*parallel).clamp(0,1),
                parallel=(clean_pre+parallel).clamp(0,1),
                matched_real=(base+a).clamp(0,1).to(base), matched_frozen=(base+b).clamp(0,1).to(base))


def compare(source, net, model, clean, data, delta, y, device):
    """Nested interventions using the very same clean-transformed linear classifier."""
    from . import engine as e
    views = counterfactual(delta, clean["aux"]["pre"], data["aux"]["pre"])
    def render(s, x, z):
        return {k:v[s].to(device) for k,v in views.items()}, {}
    obs = e.collect({source:net}, delta, torch.zeros_like(delta), render, device)
    ref = clean["features"]["first",source]
    actual = data["features"]["first",source]
    clean_img = clean["images"]["first"]
    frozen = obs["features"]["frozen",source]
    predicted = {}
    lengths = {}
    for tag, image in views.items():
        lengths[tag] = norm(image-clean_img)
        pred = pr.scores(obs["features"][tag,source], model)
        predicted["pixel_"+tag] = pred.argmax(1).byte()
    torch.testing.assert_close(lengths["matched_real"], lengths["matched_frozen"], rtol=3.e-6, atol=1.e-6)
    lengths.update(real=norm(data["images"]["first"]-clean_img),
                   real_h=norm(actual-ref), frozen_h=norm(frozen-ref))
    for tag, scores in pr.direction_controls(ref, actual, frozen, model).items():
        predicted["feature_"+tag] = scores.argmax(1).byte()
    for tag, scores in pr.paired_features(ref, actual, model, y).items():
        predicted["swap_"+tag] = scores.argmax(1).byte()
    if not torch.equal(predicted["feature_frozen"],predicted["pixel_frozen"]):
        raise ValueError("Inconsistent frozen diagnostic")
    return dict(pred=predicted, lengths=lengths)
