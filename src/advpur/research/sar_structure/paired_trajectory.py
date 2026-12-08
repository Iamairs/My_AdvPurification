"""Paired trajectory research with replay on the original full VP-SDE grid."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...common.models.image_io import prepare_model_input, restore_model_output


class TrajectoryResidual(nn.Module):
    def __init__(self, channels=1, width=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state, epsilon, normalized_time):
        clock = normalized_time.reshape(-1, 1, 1, 1).expand_as(state[:, :1])
        return self.net(torch.cat((state, epsilon, clock), dim=1))


class CorrectedScoreModel(nn.Module):
    """Network timestep is forward noise time, NOT reverse integration time."""
    def __init__(self, base, correction, noise_steps, interval, checkpointing=True):
        super().__init__()
        if not 0 <= interval[1] < interval[0] <= noise_steps:
            raise ValueError('Require 0 <= end < start <= noise_steps')
        self.base = base.eval().requires_grad_(False)
        self.correction = correction
        self.noise_steps, self.interval = int(noise_steps), tuple(map(int, interval))
        self.checkpointing = checkpointing

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, state, timesteps, **kwargs):
        if self.checkpointing and torch.is_grad_enabled() and state.requires_grad:
            output = checkpoint(lambda x, t: self.base(x, t, **kwargs), state, timesteps,
                                use_reentrant=False, preserve_rng_state=True)
        else:
            output = self.base(state, timesteps, **kwargs)
        active = (timesteps <= self.interval[0]) & (timesteps >= self.interval[1])
        if not torch.any(active):
            return output
        channels = state.shape[1]
        residual = self.correction(state, output[:, :channels], timesteps.to(state.dtype) / 1000)
        epsilon = output[:, :channels] + residual * active.to(state.dtype).view(-1, 1, 1, 1)
        return torch.cat((epsilon, output[:, channels:]), dim=1)


def _grid(t0, t1, dt, device, dtype):
    """Match torchsde's repeated floating-point additions, including the last step."""
    endpoints = torch.linspace(t0, t1, 2, device=device, dtype=dtype)
    values = [endpoints[0]]
    while bool(values[-1] < endpoints[-1]):
        values.append(torch.minimum(values[-1] + dt, endpoints[-1]))
    return torch.stack(values)


@dataclass
class EulerDrive:
    times: torch.Tensor
    increments: torch.Tensor
    noise: torch.Tensor
    seed: int

    def to(self, device):
        return EulerDrive(self.times.to(device), self.increments.to(device), self.noise.to(device), self.seed)


def sample_drive(purifier, image, seed):
    """Query ONE full-interval Brownian object in chronological order."""
    import torchsde
    t0, t1 = 1 - purifier.noise_steps / purifier.N, 1 - purifier.epsilon
    times = _grid(t0, t1, purifier.dt, image.device, image.dtype)
    noise = torch.randn(image.shape, device=image.device, dtype=image.dtype,
                        generator=torch.Generator(device=image.device).manual_seed(seed))
    bm = torchsde.BrownianInterval(t0=t0, t1=t1, size=(len(image), image[0].numel()),
                                  dtype=image.dtype, device=image.device, entropy=seed)
    increments = torch.stack([bm(a, b).reshape_as(image) for a, b in zip(times[:-1], times[1:])])
    return EulerDrive(times, increments, noise, int(seed))


def initial_state(purifier, image, noise):
    model_image = prepare_model_input(image, purifier.model_config, resize=False)
    alpha = purifier.rev_vpsde.alphas_cumprod.to(image)[purifier.noise_steps - 1]
    return model_image * alpha.sqrt() + noise.to(image) * (1 - alpha).sqrt()


def euler_states(purifier, state, drive, start=0, stop=None, *, checkpointing=False):
    """Exact Euler updates; original drift and diffusion, stored Brownian increments."""
    stop = len(drive.times) - 1 if stop is None else stop
    result = [state]
    sde = purifier.rev_vpsde
    for i in range(start, stop):
        time, next_time = drive.times[i], drive.times[i + 1]
        flat = state.flatten(1)
        if checkpointing and torch.is_grad_enabled() and flat.requires_grad:
            drift = checkpoint(sde.f, time, flat, use_reentrant=False, preserve_rng_state=True)
        else:
            drift = sde.f(time, flat)
        state = (flat + drift * (next_time-time)
                 + sde.g(time, flat) * drive.increments[i].flatten(1)).reshape_as(state)
        result.append(state)
    return torch.stack(result)


def integrate_interval(purifier, state, start_time, end_time, *, entropy, dt=None, **_):
    """Standalone diagnostic only; segmented training always reuses EulerDrive."""
    import torchsde
    times = _grid(start_time, end_time, dt or purifier.dt, state.device, state.dtype)
    bm = torchsde.BrownianInterval(t0=start_time, t1=end_time, size=(len(state), state[0].numel()),
                                  dtype=state.dtype, device=state.device, entropy=entropy)
    path = torchsde.sdeint(purifier.rev_vpsde, state.flatten(1), times,
                          method='euler', dt=dt or purifier.dt, bm=bm)
    return path.reshape(len(times), *state.shape), times


def entrance_index(purifier, drive, interval):
    timesteps = ((1-drive.times[:-1]).float()*purifier.N).long()
    indices = torch.nonzero(timesteps <= interval[0]).flatten()
    if not len(indices):
        raise ValueError('Interval contains no solver step')
    return int(indices[0])


def paired_states(purifier, clean, adversarial, noise=None, entropy=None, interval=(16, 0),
                  *, drive=None, prefix=None, checkpointing=True):
    if clean.shape != adversarial.shape:
        raise ValueError('Paired image shapes differ')
    drive = sample_drive(purifier, clean, entropy) if drive is None else drive
    if noise is not None:
        drive = EulerDrive(drive.times, drive.increments, noise, drive.seed)
    start = entrance_index(purifier, drive, interval)
    if prefix is None:
        with torch.no_grad():
            c = euler_states(purifier, initial_state(purifier, clean, drive.noise), drive, stop=start)[-1]
            a = euler_states(purifier, initial_state(purifier, adversarial, drive.noise), drive, stop=start)[-1]
    else:
        c, a = prefix
    # Detach only the frozen prefix. Keep all later state updates differentiable.
    cp = euler_states(purifier, c.detach(), drive, start=start, checkpointing=checkpointing)
    ap = euler_states(purifier, a.detach(), drive, start=start, checkpointing=checkpointing)
    return cp, ap, drive.times[start:]


def signal_scale(times, alphas):
    remaining = ((1-times).float()*1000).round().long()
    indices = (remaining-1).clamp(0, len(alphas)-1)
    return torch.where(remaining == 0, torch.ones_like(times), alphas.to(times)[indices])


def normalized_difference(cp, ap, clean, adversarial, times, alphas):
    delta = ((adversarial-clean)*2).flatten(1).square().mean(1).sqrt().clamp_min(1e-3)
    rms = (ap-cp).flatten(2).square().mean(2).sqrt()
    return rms / signal_scale(times, alphas).sqrt()[:, None] / delta[None]


def output_image(purifier, state, shape):
    output = restore_model_output((state+1)/2, shape, purifier.sampling)
    return output.clamp(0, 1) if purifier.sampling.get('clip_sde_output', False) else output


def paired_objective(cp, ap, clean, adversarial, interval, alpha_cumprod, pair_weight, *, mode, times):
    if mode not in {'reconstruction', 'endpoint', 'interval'} or pair_weight < 0:
        raise ValueError('Invalid paired loss setting')
    ci, ai = (cp[-1]+1)/2, (ap[-1]+1)/2
    rec = .5*F.mse_loss(ci, clean)+.5*F.mse_loss(ai, clean)
    denom = (adversarial-clean).flatten(1).square().mean(1).sqrt().clamp_min(1e-3)
    end = ((ai-ci).flatten(1).square().mean(1)/denom.square()).mean()
    pair = rec.new_zeros(())
    if mode == 'endpoint':
        pair = end
    elif mode == 'interval':
        middle_time = 1-(interval[0]+interval[1])/2000
        middle = int((times-middle_time).abs().argmin())
        middle_loss = normalized_difference(cp[middle:middle+1], ap[middle:middle+1], clean,
                                           adversarial, times[middle:middle+1], alpha_cumprod).square().mean()
        pair = .5*(middle_loss+end)
    near_zero=((adversarial-clean).flatten(1).square().mean(1).sqrt()<1e-3).sum()
    return rec+pair_weight*pair, {'reconstruction':rec, 'pair':pair, 'endpoint_pair':end,
                                 'near_zero_image_pairs':near_zero}


def deployable_output(purifier, correction, image, noise=None, brownian_entropy=None, interval=(16, 0)):
    from ...methods.diffpure.sde import SDEPurifier
    corrected = CorrectedScoreModel(purifier.model, correction, purifier.noise_steps, interval)
    deployment = SDEPurifier(corrected, purifier.model_config, purifier.sampling)
    return deployment(image, noise=noise, brownian_entropy=brownian_entropy)
