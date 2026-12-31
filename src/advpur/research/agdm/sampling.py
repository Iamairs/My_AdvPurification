"""Full DDPM paths with explicit common random numbers and exact replay of local VJPs."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from ...common.models.diffusion import load_diffusion
from ...methods.diffpure.sde import SDEPurifier
from ..diffpure.mstar_linear import inference
from .guidance import conditional_score, schedule, structure
from .reference import observe
from .resources import res


def prior(cfg, device):
    report = res.read_json(inference.RECORDS/"training.json")
    stage = report["stages"]["native"]
    if (report["version"] != res.VERSION or report["manifest"] != res.MANIFEST
            or report["classifiers"]["resnet18"] != res.READER):
        raise ValueError("Unexpected prior provenance")
    conf = deepcopy(cfg)
    conf["diffusion"].update(checkpoint=stage["path"], use_ema=True)
    net, process, info = load_diffusion(conf, device)
    if (info["sha256"] != stage["sha256"]
            or res.tensor_digest(net.state_dict().values()) != stage["ema"]):
        raise ValueError("Native EMA changed")
    return net, process, {key: stage[key] for key in ("path", "sha256", "ema")}


def diffpure(cfg, net, level):
    params = dict(cfg["purification"], noise_steps=level, sampling_steps=level, clip_sde_output=True)
    return SDEPurifier(net, cfg["diffusion"]["model"], params).eval().requires_grad_(False)


class _Replay(torch.autograd.Function):
    """Save one image per step, then rebuild its full deterministic Jacobian product.

    The auxiliary score itself is a derivative. Its outer backward must include
    second derivatives and mixed reference/state partials. No BPDA or adjoint SDE.
    """
    @staticmethod
    def forward(ctx, kernel, state, p, h, r, coarse, index, noise):
        ctx.kernel = kernel
        ctx.save_for_backward(state, p, h, r, coarse, index, noise)
        return kernel(state, p, h, r, coarse, index, noise, outer=False)

    @staticmethod
    def backward(ctx, incoming):
        *inputs, index, noise = ctx.saved_tensors
        with torch.enable_grad():
            leaves = [x.detach().requires_grad_(True) for x in inputs]
            out = ctx.kernel(*leaves, index, noise, outer=True)
            grads = torch.autograd.grad(out, leaves, incoming, allow_unused=True)
        return None, *grads, None, None


class DDPM:
    """The native epsilon/learned-range sampler with coefficients resident on the device."""
    def __init__(self, unet, process, guide, settings):
        if (process.model_mean_type.name != "EPSILON" or process.model_var_type.name != "LEARNED_RANGE"
                or process.rescale_timesteps or list(process.timestep_map) != list(range(process.num_timesteps))):
            raise ValueError("Requires native unrespaced epsilon prediction with learned variance")
        self.unet, self.guide, self.process = unet, guide, process
        self.settings = settings
        self.plan = settings["sampling"]
        self.device = next(unet.parameters()).device
        self.coeff = torch.as_tensor(np.stack([
            process.sqrt_alphas_cumprod, process.sqrt_one_minus_alphas_cumprod,
            process.sqrt_recip_alphas_cumprod, process.sqrt_recipm1_alphas_cumprod,
            process.posterior_mean_coef1, process.posterior_mean_coef2,
            process.posterior_log_variance_clipped, np.log(process.betas),
        ], axis=1), dtype=torch.float32, device=self.device)

    def posterior(self, state, index):
        eps, logit = self.unet(state, index).chunk(2, dim=1)
        _, _, inv, invm, first, second, low, high = self.coeff.index_select(0, index).unbind(1)
        def expand(x):
            return x[:, None, None, None]
        start = (expand(inv)*state-expand(invm)*eps).clamp(-1, 1)
        frac = (logit+1)/2
        logvar = frac*expand(high)+(1-frac)*expand(low)
        return expand(first)*start+expand(second)*state, logvar, start

    def kernel(self, policy):
        levels = self.plan["levels"]
        weights = self.coeff.new_tensor([schedule(i+1, policy, self.plan) for i in range(levels)])

        def advance(state, p, h, r, coarse, index, noise, *, outer):
            mean, logvar, _ = self.posterior(state, index)
            if policy.scale:
                g = conditional_score(self.guide, state, p, h, coarse, policy,
                                      self.plan["sar_beta"], outer=outer)
                factor = weights.index_select(0, index)*r
                mean = mean+factor[:, None, None, None]*logvar.exp()*g
            return mean+(index != 0)[:, None, None, None]*torch.exp(.5*logvar)*noise
        return advance

    def run(self, x, policy, seed, *, observation=None, obs_seed=None, temperature=None,
            gate=None, replay=True, trace=None, kernel=None):
        """Supply external gates only for controls, never for adaptive attacks."""
        outer = torch.is_grad_enabled() and x.requires_grad
        if outer and (observation is not None or gate is not None):
            raise ValueError("Adaptive evaluation must recompute the reference and gate from x")
        if not policy.scale:
            p = h = x.new_empty((len(x), 0))
            r = x.new_ones(len(x))
        else:
            if observation is None:
                observation = observe(self.guide, x, self.settings["observation"],
                                      seed+1000000 if obs_seed is None else obs_seed, multi=policy.multi)
            p, h = observation.prob, observation.feature
            r = gate if gate is not None else observation.reliability(
                policy.gate, temperature if temperature is not None else dict(entropy=1., variance=1.))
        coarse = structure(x, policy.sar)
        rng = torch.Generator(device=x.device).manual_seed(int(seed))
        def draw():
            return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)
        levels = self.plan["levels"]
        a, b = self.coeff[levels-1, :2]
        state = a*(2*x-1)+b*draw()
        advance = self.kernel(policy) if kernel is None else kernel
        for i in reversed(range(levels)):
            index = torch.full((len(x),), i, device=x.device, dtype=torch.long)
            if trace is not None:
                trace(i+1, state, p, h, r, coarse, index)
            args = (state, p, h, r, coarse, index, draw())
            if outer and replay:
                state = _Replay.apply(advance, *args)
            else:
                state = advance(*args, outer=outer)
        if trace is not None:
            trace(0, state, p, h, r, coarse, None)
        return ((state+1)*.5).clamp(0, 1)
