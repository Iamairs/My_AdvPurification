"""Match signal-to-noise ratios across a native RGB U-Net and the continuous VP mirror."""
from __future__ import annotations

import math

import torch
from torch import nn

from ....common.artifacts import atomic_json, file_hash
from ....common.config import ROOT
from ....common.models.upstream import guided_package
from ....methods.diffpure import score_model
from ..mstar_linear import first_geometry as fg, readout
from ..mstar_linear.resources import save_tensor, tensor_digest
from ..reference_mechanism import ablation, conditioned, embedding, regression
from . import protocol as p, train

NAMES = ("shared", "mirror")


def vp_time(alpha):
    """Invert alpha_bar(t) = exp(-.1 t - 9.95 t^2)."""
    a = torch.as_tensor(alpha, dtype=torch.float64)
    if not torch.isfinite(a).all() or not ((0 < a) & (a <= 1)).all():
        raise ValueError("Invalid cumulative alpha")
    gamma = -a.log()
    return 2*gamma / (.1 + (.01 + 39.8*gamma).sqrt())


class VPEpsilon(nn.Module):
    """Continuous VP's original network returns epsilon, before conversion to a score."""
    def __init__(self, model, process):
        super().__init__()
        self.net = model
        times = vp_time(process.alphas_cumprod)
        if times[:180].min() <= 0 or times[:180].max() > 1:
            raise ValueError("First 180 levels must remain in the VP training domain")
        self.register_buffer("times", times[:180].float())

    def forward(self, x, t):
        return self.net(x, self.times[t]*999)


@torch.no_grad()
def check_score(adapter, utils, library, device):
    sde = library.VPSDE(beta_min=.1, beta_max=20., N=1000)
    score = utils.get_score_fn(sde, adapter.net, train=False, continuous=True)
    x = torch.linspace(-1, 1, 3*3*32*32, device=device).view(3, 3, 32, 32)
    index = torch.tensor([0, 99, 179], dtype=torch.long, device=device)
    t = adapter.times[index]
    expected = -score(x, t) * sde.marginal_prob(torch.zeros_like(x), t)[1][:, None, None, None]
    actual = adapter(x, index)
    torch.testing.assert_close(expected, actual, atol=1.e-6, rtol=1.e-6)
    return float((expected-actual).abs().max())


def load_prior(cfg, samples, name, device):
    settings = cfg["cifar_readout"]
    if name == "shared":
        model, proc, train_info = train.load(cfg, samples, device)
        layout = settings["rgb_model"]
        meta = dict(name=name, sha256=train_info["sha256"], ema=train_info["ema"],
                    train=train_info["identity"]["training"], step=train_info["step"],
                    parameters=train_info["parameters"], model=layout)
    elif name == "mirror":
        raw, info, layout, utils, lib = score_model.load_score_model(cfg, device)
        raw_cfg = info["score_model_config"]
        if (info["sha256"] != settings["score_sha256"] or raw_cfg["model"]["scale_by_sigma"]
                or raw_cfg["training"]["sde"] != "vpsde" or not raw_cfg["training"]["continuous"]
                or not raw_cfg["data"]["centered"] or layout != {"image_size": 32, "in_channels": 3}):
            raise ValueError("Unexpected continuous VP mirror")
        _, factory = guided_package()
        proc = factory.create_gaussian_diffusion(steps=1000, learn_sigma=False, noise_schedule="linear")
        model = VPEpsilon(raw, proc).to(device).eval().requires_grad_(False)
        error = check_score(model, utils, lib, device)
        meta = dict(name=name, sha256=info["sha256"], config=info["score_config_sha256"],
                    source="fusing/cifar10-ddpmpp-deep-vp", official_equivalence_verified=False,
                    parameters=sum(v.numel() for v in model.parameters()),
                    eps_error=error, model=layout,
                    time={str(k): float(model.times[k-1]) for k in (1, 60, 100, 140, 180)})
    else:
        raise ValueError("Expected shared or mirror")
    pur = readout.sampler(model, proc, {"diffusion": {"model": layout}}, 180)
    meta["sigmas"] = {str(k): fg.sigma(proc, k) for k in (60, 100, 140, 180)}
    meta["schedule"] = [int(v)+1 for v in torch.linspace(0, 179, 20).round().flip(0)]
    if pur.steps != 20 or pur.sampler != "ddim" or pur.sampling["ddim_eta"] != 0:
        raise ValueError("Unexpected reverse schedule")
    return pur, meta


def restore(cfg, samples, net, name, device):
    """Fit one clean 1024 -> 512 readout per prior with the original 60-epoch protocol."""
    pur, meta = load_prior(cfg, samples, name, device)
    settings = cfg["cifar_readout"]["readout"]
    if samples.fingerprint["split"] != "train" or len(samples) != 2334 or net.training:
        raise ValueError("Incorrect regression split or model mode")
    folder = p.output(cfg)/name
    path = folder/"reader.json"
    identity = dict(prior=meta, data=samples.stamp(), classifier=cfg["classifier"]["sha256"],
                    settings=settings, torch=str(torch.__version__),
                    code=p.code(__file__, readout.__file__, readout.tr.__file__, ablation.__file__,
                                conditioned.__file__, embedding.__file__, regression.__file__,
                                score_model.__file__, ROOT/"src/advpur/common/models/diffusion.py"))
    if not path.exists():
        x, y, field = readout.descriptors(pur, net, samples.clean, settings, device)
        regressor, trace = readout.regress(x, y, settings)
        digest = save_tensor(folder/"reader.pt", dict(identity=identity, reader=regressor.state_dict(), trace=trace))
        atomic_json(path, dict(identity=identity, trace=trace, sha256=digest, field=field,
                               observations=tensor_digest([x]), targets=tensor_digest([y])))
        print(name, "readout fitted", trace[0], trace[-1], flush=True)
    regressor = readout.load_readout(folder, identity, device)
    model = readout.LinearRestore(pur, net, regressor, settings["actual"], settings["condition"])
    return model.eval().requires_grad_(False), p.read(path)


def gradient_check(model, train, device):
    """A clean training sample exercises all DDIM steps, reference and image correction."""
    if train.fingerprint["split"] != "train":
        raise ValueError("Use a training image for this implementation check")
    x = train.clean[:1].to(device).clone().requires_grad_()
    z = torch.randn(x.shape, generator=torch.Generator(device=device).manual_seed(100100), device=device)
    image = model(x, noise=z)
    with torch.no_grad():
        mirror = model(x.detach(), noise=z)
        torch.testing.assert_close(mirror, image.detach(), atol=1.e-6, rtol=0)
    logits = model.classifier(image)
    gradient, = torch.autograd.grad(logits.square().mean(), x)
    norm = float(gradient.norm())
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Missing full-chain input gradient")
    return dict(train_id=train.ids[0], input_gradient_norm=norm,
                max_forward_gap=float((mirror-image.detach()).abs().max()), fixed_draw=True)
