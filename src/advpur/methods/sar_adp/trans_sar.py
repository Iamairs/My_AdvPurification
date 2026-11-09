from __future__ import annotations

import torch
from torch import nn

from ...common.config import ROOT, resolve_path
from ...common.models.upstream import trans_sar_module


class TransSARTeacher(nn.Module):
    """Preserve original test.py preprocessing (uint8+1)/256 and inverse."""
    def __init__(self, checkpoint, device="cpu"):
        super().__init__()
        path = resolve_path(checkpoint)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if all(key.startswith("module.") for key in state):
            state = {key[7:]: value for key, value in state.items()}
        self.model = trans_sar_module().TransSARV2()
        self.model.load_state_dict(state, strict=True)
        self.to(device).eval().requires_grad_(False)

    def forward(self, x):
        if x.shape[-2:] != (128, 128) and (x.shape[-1] % 32 or x.shape[-2] % 32):
            raise ValueError("TransSAR native shape must be divisible by 32")
        return (self.model((x*255+1)/256)*256-1)/255
