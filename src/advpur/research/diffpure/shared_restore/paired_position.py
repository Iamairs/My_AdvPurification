"""Train two placements of each sample in one periodic low-time model. No views are needed at inference."""
import torch

from . import attribution, translation


MODES = ("uniform", "anchor", "symmetric", "combined")
SHIFT_SEED = 270113


def settings(mode):
    if mode not in MODES:
        raise ValueError("Unknown placement strategy")
    enabled = mode in ("symmetric", "combined")
    return dict(anchor=mode in ("anchor", "combined"), image=2. if enabled else 0.,
                semantics=.25 if enabled else 0., seed=SHIFT_SEED)


def shifts(mode, steps):
    policy = settings(mode)
    rng = torch.Generator(device="cpu").manual_seed(policy["seed"])
    delta = torch.randint(0, 128, (steps, 8, 2), generator=rng)
    if policy["anchor"]:
        delta[:, ::2] = 0
    return delta


def duplicate(batch):
    """Select the first of each source pair. The two independent epsilon samples are unchanged."""
    x, clean, target, field, t, eps = batch
    if (len(x) != 8 or len(clean) != 10 or len(target) != 8 or len(field) != 8 or len(t) != len(eps) or len(t) != 2):
        raise ValueError("Expected 4 pairs and 2 diffusion samples")
    def both(z):
        return z[:8:2].repeat_interleave(2, dim=0)
    return both(x), torch.cat((both(clean), clean[8:])), both(target), both(field), t, eps


class Paired(translation.Aligned):
    def estimate(self, x, hint, *, source):
        self.z, self.vector = super().estimate(x, hint, source=source)
        self.observed = x
        return self.z, self.vector


def mismatch(y, scale):
    if len(y) == 0 or len(y) % 2:
        raise ValueError("Need adjacent pairs")
    return ((y[::2]-y[1::2])/scale).square().mean()


def objective(model, readers, batch, config, amp):
    if config["source"] != "self" or config["high"]:
        raise ValueError("Only low-time conditioning is used")
    paired = Paired(model, batch[-1])
    base, stats = attribution.objective(paired, readers, duplicate(batch[:-1]), config, amp)
    image = mismatch(paired.z, model.radius)
    vector = mismatch(paired.vector, model.scale)
    weight = config["paired"]
    loss = base+weight["image"]*image+weight["semantics"]*vector
    edit = ((paired.z.detach()-paired.observed)*255).flatten(1).square().mean(1).sqrt().mean()
    return loss, torch.cat([loss.detach().view(1), stats[1:], torch.stack([image.detach(), vector.detach(), edit])])
