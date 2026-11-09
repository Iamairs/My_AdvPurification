from __future__ import annotations

import torch
from torch import nn


class ExpertEnsemble(nn.Module):
    """Upstream RRPD random positive weights, shared across a batch, then /n.

    `scale=official` retains the extra /n in the released code. Paper probability
    fusion is separately selectable; it is not silently substituted for logits.
    """
    def __init__(self, experts, random_weights=True, fusion="logits", scale="official", per_sample=False):
        super().__init__()
        if not experts or fusion not in {"logits", "probabilities"} or scale not in {"official", "normalized"}:
            raise ValueError("Invalid expert ensemble configuration")
        self.experts = nn.ModuleList(experts)
        self.random_weights, self.fusion, self.scale, self.per_sample = random_weights, fusion, scale, per_sample

    def forward(self, x):
        outputs = torch.stack([model(x) for model in self.experts], dim=0)
        if self.fusion == "probabilities":
            outputs = outputs.softmax(dim=-1)
        shape = (len(self.experts), len(x) if self.per_sample else 1, 1)
        weights = torch.rand(shape, device=x.device, dtype=outputs.dtype) if self.random_weights else torch.ones(shape, device=x.device, dtype=outputs.dtype)
        weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-12)
        output = (outputs * weights).sum(0)
        if self.scale == "official":
            output = output / len(self.experts)
        # CE expects logits; log probabilities preserve the probability-mixture decision.
        return output if self.fusion == "logits" else output.clamp_min(1e-12).log()
