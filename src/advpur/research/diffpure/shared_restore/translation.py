"""Translation controls for a shared denoiser. No target center, position label or template."""
import torch
from torch import nn

from . import attribution


MODES = ("circular", "shifted", "equivariant", "predict")
OFFSETS = ((0, 0), (3, -5), (16, -16), (-16, 16), (-29, 21))


def settings(mode):
    if mode not in MODES:
        raise ValueError("Unregistered spatial control")
    return dict(base="read" if mode == "predict" else "low",
                periodic=mode != "shifted", augment=mode != "circular")


def boundary(net, periodic):
    """Change only the finite image extension. Pointwise convolutions stay untouched."""
    affected = []
    for name, layer in net.named_modules():
        if isinstance(layer, nn.Conv2d) and layer.padding != (0, 0):
            if layer.padding != (1, 1) or layer.kernel_size != (3, 3):
                raise ValueError("Unexpected kernel size or border")
            layer.padding_mode = "circular" if periodic else "zeros"
            affected.append(name)
    if not affected:
        raise ValueError("No compatible spatial layers")
    return affected


def translate(x, offset):
    """Independent cyclic shifts. Index only within each image, never across examples."""
    if (x.ndim != 4 or x.size(1) != 1 or offset.shape != (len(x), 2)
            or offset.dtype != torch.long or offset.device != x.device):
        raise ValueError("Expected grayscale samples and one pair of integer offsets per sample")
    h, w = x.shape[2:]
    y = (torch.arange(h, device=x.device)[None, :]-offset[:, 0:1]) % h
    z = (torch.arange(w, device=x.device)[None, :]-offset[:, 1:2]) % w
    indices = y[:, :, None]*w+z[:, None, :]
    return x.flatten(1).gather(1, indices.flatten(1)).reshape_as(x)


class Aligned:
    """Expose the inverse-shifted image to the original paired loss and frozen teachers."""

    def __init__(self, base, shifts):
        self.base, self.shifts = base, shifts
        self.backbone, self.scale, self.alpha = base.backbone, base.scale, base.alpha

    def estimate(self, x, hint, *, source):
        if source not in ("self", "none") or hint is not None:
            raise ValueError("Low-time estimates only")
        shifted = translate(x, self.shifts)
        z, v = self.base.estimate(shifted, source=source)
        return translate(z, -self.shifts), v


def objective(model, readers, batch, config, amp):
    if config["high"] or config["source"] not in ("self", "none"):
        raise ValueError("This controlled translation study uses only a low-time descriptor")
    return attribution.objective(Aligned(model, batch[-1]), readers, batch[:-1], config, amp)


def outputs(model, x, *, source="self"):
    """Read the semantic output and the image at the original input coordinates."""
    if source not in ("self", "none"):
        raise ValueError("Unsupported condition")
    return model.estimate(x, source=source)


def mean_over_phases(model, x, *, source="self", batch=8):
    """Exact 16x16 phase average for offline inspection, with ordinary input gradients."""
    if not 1 <= batch <= 256:
        raise ValueError("Invalid phase batch size")
    phases = [(dy, dx) for dy in range(16) for dx in range(16)]
    total = x.new_zeros(x.shape, dtype=torch.float64)
    for start in range(0, len(phases), batch):
        group = phases[start:start+batch]
        images = torch.cat([x.roll(offset, (-2, -1)) for offset in group])
        proposals = outputs(model, images, source=source)[0].split(len(x))
        rolled = [z.roll((-dy, -dx), (-2, -1)) for (dy, dx), z in zip(group, proposals)]
        total = total+torch.stack(rolled).double().sum(0)
    return (total/256).to(x.dtype)
