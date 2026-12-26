"""Supervise the size and direction of image edits using paired training data alone."""
import torch

from . import attribution, interventions, translation


MODES = ("mixed", "interval", "both")
SEED = 261229
LEVELS = (.25, .50, .75)


def settings(mode):
    if mode not in MODES:
        raise ValueError("Invalid change of training strength")
    return dict(mixed=mode in ("mixed", "both"), penalty=2. if mode in ("interval", "both") else 0.,
                levels=list(LEVELS), seed=SEED, floor=.5)


def scales(mode, steps):
    """Keep both clean examples and the first example of each of the three damaged pairs intact."""
    options = settings(mode)
    values = torch.ones(steps, 8, 1, 1, 1)
    if options["mixed"]:
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        indices = torch.randint(len(LEVELS), (steps, 3), generator=generator)
        values[:, 3::2, 0, 0, 0] = torch.tensor(LEVELS)[indices]
    return values


def attenuate(x, clean, scale):
    if scale.shape != (len(x), 1, 1, 1) or x.shape != clean.shape:
        raise ValueError("A strength is required for every pair")
    # Keep the original bit pattern when the amplitude is unchanged.
    return torch.where(scale == 1, x, clean+scale*(x-clean))


def interval_loss(x, z, clean, scale, floor=.5):
    """Asymmetric cost. Small edits towards the paired target remain unpenalized."""
    if scale.shape != (len(x), 1, 1, 1) or not 0 < floor <= 1:
        raise ValueError("Invalid strength or floor")
    _, rest = interventions.split(x, z, clean)
    return (rest*(255/8)/scale.clamp_min(floor)).square().mean()


class TrainingPair(translation.Aligned):
    """Keep a reference to the same restored image that the original paired loss receives."""

    def estimate(self, x, hint, *, source):
        self.restored, descriptor = super().estimate(x, hint, source=source)
        return self.restored, descriptor


def objective(model, readers, batch, config, amp):
    x, clean, target, field, t, eps, move, scale = batch
    if config["source"] != "self" or config["high"]:
        raise ValueError("Expected the low-time self-feedback model")
    truth = clean[:len(x)]
    observed = attenuate(x, truth, scale)
    aligned = TrainingPair(model, move)
    inputs = (observed, clean, target, field, t, eps)
    loss, stats = attribution.objective(aligned, readers, inputs, config, amp)
    opt = config["amplitude"]
    outside = interval_loss(observed, aligned.restored, truth, scale, opt["floor"])
    if opt["penalty"]:
        loss = loss+opt["penalty"]*outside
    return loss, torch.cat([loss.detach().view(1), stats[1:], outside.detach().view(1)])
