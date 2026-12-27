"""One frozen U-Net with a time condition and low-rank increments on decoder convolutions."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....common.models.upstream import guided_package
from .paired_path import Schedule
from ..shared_restore.cues import early


class KernelUpdate(nn.Module):
    """Rank r in output-channel vs. flattened input-channel and spatial dimensions."""

    def __init__(self, conv, rank):
        super().__init__()
        if not isinstance(conv, nn.Conv2d) or rank < 1:
            raise ValueError("Expected a Conv2d and a positive rank")
        width = math.prod(conv.weight.shape[1:])
        self.down = nn.Parameter(torch.empty(rank, width))
        self.up = nn.Parameter(torch.zeros(conv.out_channels, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, weight):
        return weight+(self.up@self.down).reshape_as(weight)


class DecoderUpdate(nn.Module):
    """Apply low-rank weights functionally. No changes to the frozen observer path."""

    def __init__(self, block, rank):
        super().__init__()
        self.names = []
        self.updates = nn.ModuleList()
        for name, module in block.named_modules():
            if isinstance(module, nn.Conv2d):
                self.names.append(name+".weight" if name else "weight")
                self.updates.append(KernelUpdate(module, rank))

    def forward(self, block, *args):
        weights = {name: update(block.get_parameter(name))
                   for name, update in zip(self.names, self.updates, strict=True)}
        return torch.func.functional_call(block, weights, args, strict=False)


class PairedNoise(nn.Module):
    """The observer keeps its original parameters even when the student is trained."""

    def __init__(self, backbone, constant, rank=4):
        super().__init__()
        if (constant.ndim != 1 or backbone.num_classes is not None or backbone.in_channels != 1
                or backbone.out_channels != 2 or backbone.model_channels % 2):
            raise ValueError("Expected a grayscale, unconditional two-output U-Net")
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer("constant", constant.detach().clone())
        self.adapters = nn.ModuleDict(dict(
            projection=nn.Linear(len(constant), 4*backbone.model_channels),
            decoder=nn.ModuleList(DecoderUpdate(block, rank) for block in backbone.output_blocks)))
        # Every variant starts at the same frozen noise predictor.
        nn.init.zeros_(self.adapters["projection"].weight)
        nn.init.zeros_(self.adapters["projection"].bias)

    def condition(self, v):
        if v.ndim != 2 or v.shape[1:] != self.constant.shape:
            raise ValueError("One pooled semantic reference per image")
        return self.adapters["projection"](F.layer_norm(v, (v.size(1),)))

    def forward(self, state, time, hint):
        m = self.backbone
        if state.ndim != 4 or state.size(1) != 1 or time.shape != (len(state),) or len(hint) != len(state):
            raise ValueError("Mismatched state, time or hint")
        t = guided_package()[0].timestep_embedding(time, m.model_channels)
        e = m.time_embed(t)
        h = state.to(m.dtype)
        skips = []
        for block in m.input_blocks:
            h = block(h, e)
            skips.append(h)
        h = m.middle_block(h, e)
        decoder_time = e+hint
        for block, change, skip in zip(m.output_blocks, self.adapters["decoder"], reversed(skips), strict=True):
            h = change(block, torch.cat([h, skip], dim=1), decoder_time)
        return m.out(h.to(state.dtype))[:, :1]

    def hints(self, v, policy="all"):
        if policy not in ("all", "off", "first", "constant"):
            raise ValueError("Unknown placement")
        value = self.condition(self.constant.expand_as(v) if policy == "constant" else v)
        empty = torch.zeros_like(value)
        return [value if (policy not in ("first", "off") or (policy == "first" and i == 0)) else empty
                for i in range(20)]

    def sample(self, schedule, image, noise, v, *, policy="all", record=None, runner=None):
        hints = self.hints(v, policy)

        def predict(state, t, k):
            if runner is not None:
                if torch.is_grad_enabled():
                    raise ValueError("Cached replay is only for fixed-input evaluation")
                return runner(state.contiguous(), t, hints[k].contiguous())["eps"]
            if torch.is_grad_enabled() and (state.requires_grad or hints[k].requires_grad):
                return checkpoint(self, state, t, hints[k], use_reentrant=False, preserve_rng_state=True)
            return self(state, t, hints[k])

        return schedule.run(predict, image, noise, record)


def purify(observer, model, image, field=None, reference_field=None, *, policy="all", correct=False):
    """Differentiable C (or B with policy=constant). No teacher images, masks, or labels."""
    if model.backbone is not observer.purifier.model:
        raise ValueError("Observation and sampling must share the U-Net")
    schedule = Schedule(observer.purifier.process)
    field = torch.randn_like(image) if field is None else field
    reference_field = torch.randn_like(image) if reference_field is None else reference_field
    if policy == "constant" and not correct:
        v = model.constant.expand(len(image), -1)
    else:
        v = early(observer, image, reference_field)[1]
    result = .5*(model.sample(schedule, image, field, v, policy=policy)
                 +model.sample(schedule, image, -field, v, policy=policy))
    return observer.correct(result, v) if correct else result
