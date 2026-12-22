"""Direct VP-SDE integration with a constant per-image residual drift."""
import torch
from torch import nn


class GuidedDrift(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, original, shift, duration):
        super().__init__()
        self.original = original
        # The solver operates in [-1,1], while shift is in image units.
        self.rate = 2 * shift.flatten(1) / duration

    def f(self, t, x):
        if x.shape != self.rate.shape:
            raise ValueError("Drift correction and state must have identical shapes")
        return self.original.f(t, x) + self.rate

    def g(self, t, x):
        return self.original.g(t, x)


def guided_vp(purifier, image, shift, noise, entropy):
    """Apply the correction at every Euler step without detaching its gradient."""
    if (purifier.gradient_mode != "direct" or purifier.rand_t or purifier.noise_steps <= 0
            or purifier.output_correction is not None or purifier.score_type != "guided_diffusion"):
        raise ValueError("Requires direct VP integration with a fixed start and no postprocessing")
    if shift.shape != image.shape or noise.shape != image.shape:
        raise ValueError("Expected native single-channel inputs and a per-pixel correction")
    import torchsde
    from ...common.models.image_io import prepare_model_input, restore_model_output

    state = prepare_model_input(image, purifier.model_config)
    sde = purifier.rev_vpsde
    alpha = (1 - sde.discrete_betas).cumprod(0).to(state)[purifier.noise_steps - 1]
    initial = (state * alpha.sqrt() + noise * (1-alpha).sqrt()).flatten(1)
    start, end = 1 - purifier.noise_steps / 1000, 1 - purifier.epsilon
    times = torch.linspace(start, end, 2, device=image.device, dtype=image.dtype)
    path = torchsde.BrownianInterval(t0=start, t1=end, size=initial.shape,
                                    dtype=image.dtype, device=image.device, entropy=entropy)
    dynamics = GuidedDrift(sde, shift, end-start)
    solution = torchsde.sdeint(dynamics, initial, times, method="euler", dt=purifier.dt, bm=path)
    result = (solution[-1].reshape_as(state) + 1) / 2
    return restore_model_output(result, image.shape, purifier.sampling).clamp(0, 1)
