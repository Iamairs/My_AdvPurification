"""Same Gaussian draws and nominal levels as on MSTAR. All RGB channels are kept."""
from __future__ import annotations

import math
from collections import defaultdict

import torch

from .. import trajectory_reference as tr
from ..mstar_linear import first_geometry as fg, first_controls as controls
from ..mstar_linear.cross_attack import response as r
from . import protocol as p

REPEAT = ("noise100", "matched100", "weak", "first", "train_zero", "q140",
          "ddim01", "ddim20", "shared_guided")
BASE = ("raw", "blur1", "blur2", "noise100", "wiener")
FACTOR = {100: ("matched100", "over100", "weak", "first"),
          140: ("matched140", "over140", "weak140", "q140")}
VIEWS = (*BASE, "matched60", "q0", "q60", *FACTOR[100], "mstar_zero", "train_zero",
         *FACTOR[140], "ddim01", "ddim10", "ddim20", "shared_guided")


def slices(n, batch):
    for start in range(0, n, batch):
        yield slice(start, min(start+batch, n))


def estimate(pur, x, z, q, e):
    """Use original q_sample and x0 conversion. Return both the unclipped x0 and epsilon."""
    if x.shape != z.shape or x.ndim != 4 or x.shape[1] != 3 or not 0 <= q <= e <= 180 or e < 1:
        raise ValueError("Expected matching RGB images and a valid pair of noise levels")
    proc = pur.process
    low, high = fg.sigma(proc, q) if q else 0., fg.sigma(proc, e)
    t = torch.full((len(x),), e-1, dtype=torch.long, device=x.device)
    state = proc.q_sample(2*x-1, t, noise=z*(low/high))
    cache = {}

    def network(*args, **kwargs):
        output = pur.noise_model(*args, **kwargs)
        cache["eps"] = output[:, :3]
        return output

    def inspect(value):
        cache["pre"] = (value+1)*.5
        return value

    result = proc.p_mean_variance(network, state, t, clip_denoised=True, denoised_fn=inspect)
    raw, eps = cache["pre"], cache["eps"]
    torch.testing.assert_close(raw, x + low*z - high*eps, atol=1.5e-6, rtol=0)
    torch.testing.assert_close(raw.clamp(0, 1), (result["pred_xstart"]+1)*.5, rtol=0, atol=0)
    return raw, eps


def calibrate(delta, before, high, low):
    if not 0 < low < high or not (r.norm(delta) > 0).all():
        raise ValueError("Expected nonzero calibration pairs and ordered coefficients")
    gain = float(r.projection(delta, before)[0].mean())
    if not math.isfinite(gain) or gain >= 1:
        raise ValueError("Calibration has no finite positive root")
    strength = high/(1-gain)
    # Always report whether the training projection can actually cross zero in [low, high].
    return dict(gain=gain, low=low, high=high, root=strength, inside=low <= strength <= high)


@torch.no_grad()
def calibration(pur, train, train10, field, device, batch):
    if train.fingerprint["split"] != "train" or len(train10) != len(field) or len(field) != 500:
        raise ValueError("No validation or test data in calibration")
    high, low = (fg.sigma(pur.process, i) for i in (180, 100))
    normal = train.clean[:len(field)]
    def raw(x):
        return torch.cat([estimate(pur, x[s].to(device), field[s].to(device), 100, 180)[0].cpu()
                          for s in slices(len(field), batch)])
    clean, attacked = raw(normal), raw(train10)
    meta = calibrate(train10-normal, attacked-clean, high, low)
    ratio = meta["root"]/high
    corrected = torch.lerp(train10+low*field, attacked, ratio)-torch.lerp(normal+low*field, clean, ratio)
    meta["verify_mean"] = float(r.projection(train10-normal, corrected)[0].mean())
    if abs(meta["verify_mean"]) >= 1.e-5:
        raise ValueError("Training mean projection was not cancelled")
    previous = p.read(p.MSTAR/"protocol.json")["train"]
    if previous["dataset"] != "mstar_soc_linear_v1_20261214":
        raise ValueError("Unexpected transfer comparison")
    meta["mstar_gain"] = previous["training_gain"]
    meta["mstar_coefficient"] = high/(1-previous["training_gain"])
    return meta


def blur_rgb(x, width):
    return controls.blur(x.reshape(-1, 1, *x.shape[-2:]), width).reshape_as(x)


class Observation:
    def __init__(self, model, meta, probe, device):
        self.model = model
        self.pur = model.purifier
        self.low = meta["low"]
        self.high = meta["high"]
        self.local = meta["root"]
        self.external = meta["mstar_coefficient"]
        self.filt = tuple(v.to(device) for v in r.linear_filter(probe, self.low))

    def render(self, x, z, *, repeat=False, verify=False):
        y = x+self.low*z
        pre, eps = estimate(self.pur, x, z, 100, 180)
        normal, predicted = estimate(self.pur, x, z, 100, 100)
        q140, high140 = estimate(self.pur, x, z, 140, 180)
        before = dict(matched100=normal, weak=y-self.low*eps,
                      first=pre, train_zero=torch.lerp(y, pre, self.local/self.high), q140=q140)
        images = dict(noise100=y.clamp(0, 1))
        first, middle, final = tr.trajectory(self.pur, x, z)
        if verify:
            torch.testing.assert_close(first, estimate(self.pur, x, z, 180, 180)[0].clamp(0, 1),
                                       rtol=0, atol=0)
        images.update(ddim01=first, ddim20=final)
        if not repeat:
            mid = fg.sigma(self.pur.process, 140)
            matched140, predicted140 = estimate(self.pur, x, z, 140, 140)
            obs140 = x+mid*z
            before.update(over100=y-self.high*predicted, matched140=matched140,
                          over140=obs140-self.high*predicted140, weak140=obs140-mid*high140,
                          mstar_zero=torch.lerp(y, pre, self.external/self.high))
            for name, q, e in (("q0", 0, 180), ("q60", 60, 180), ("matched60", 60, 60)):
                before[name] = estimate(self.pur, x, z, q, e)[0]
            images.update(raw=x, ddim10=middle, blur1=blur_rgb(x, 1), blur2=blur_rgb(x, 2),
                          wiener=r.filter_image(self.filt, y))
        images.update({k: v.clamp(0, 1) for k, v in before.items()})
        obs = tr.responses(self.model.classifier, images["first"])[0]
        pos = self.model.reader(obs)
        neg = self.model.reference(x, -z)
        target = (pos+neg)*.5
        guided = self.model.correct(final, target)
        if verify:
            check, alt = self.model.observe(x, z)
            torch.testing.assert_close(check, images["first"], atol=1.e-6, rtol=0)
            torch.testing.assert_close(alt, pos, atol=2.e-5, rtol=1.e-5)
            torch.testing.assert_close(guided, self.model(x, z), atol=1.e-6, rtol=0)
        if (guided-final).abs().max() > 6/255+2.e-6:
            raise ValueError("Unexpected correction magnitude")
        images["shared_guided"] = guided
        head = self.model.classifier.backbone.fc
        targets = dict(target=head(target), single=head(pos))
        expected = REPEAT if repeat else VIEWS
        if set(images) != set(expected):
            raise ValueError("Unexpected observation set")
        return {k: images[k] for k in expected}, before, targets


@torch.no_grad()
def observe(observer, x, z, device, batch, *, repeat=False, verify=False):
    """Transient views. No evaluation labels, IDs or paired clean inputs are passed to render."""
    if x.shape != z.shape:
        raise ValueError("Unpaired Gaussian field")
    output = [defaultdict(list) for _ in range(3)]
    for s in slices(len(x), batch):
        values = observer.render(x[s].to(device), z[s].to(device),
                                 repeat=repeat, verify=verify and s.start == 0)
        for group, entries in zip(output, values, strict=True):
            for k, tensor in entries.items():
                group[k].append(tensor.detach().cpu())
    images, pre, targets = [{k: torch.cat(v) for k, v in group.items()} for group in output]
    for k, v in images.items():
        if (v.shape != x.shape or v.dtype != torch.float32 or v.min() < 0 or v.max() > 1
                or not v.isfinite().all()):
            raise ValueError("Invalid RGB image "+k)
    if any(not v.isfinite().all() for v in (*pre.values(), *targets.values())):
        raise ValueError("Nonfinite first estimate or reference")
    return images, pre, targets
