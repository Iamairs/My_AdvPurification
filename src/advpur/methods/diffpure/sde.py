"""Original DiffPure VP-SDE drift and torchsde adjoint integration.

Only model I/O adapters are project-specific. The upstream RevVPSDE class is
compiled unmodified from the pinned source, avoiding its CLI/unused dependencies.
"""
from __future__ import annotations

import ast
import copy
import gc
import math
import types
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...common.config import ROOT
from ...common.models.image_io import prepare_model_input, restore_model_output


@lru_cache(maxsize=1)
def original_sde_class():
    path = ROOT / "third_party/diffpure/runners/diffpure_sde.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"_extract_into_tensor", "RevVPSDE"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    if {node.name for node in nodes} != names:
        raise RuntimeError("Pinned DiffPure SDE definitions changed")
    namespace = {"torch": torch, "np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["RevVPSDE"]


class SDEPurifier(nn.Module):
    def __init__(self, model, model_config, purification, score_utils=None, sde_library=None):
        super().__init__()
        self.model = model
        self.model_config = copy.deepcopy(model_config)
        self.sampling = copy.deepcopy(purification)
        self.output_correction = None
        correction = purification.get("response_correction")
        if correction is not None:
            from ...research.sar_structure.response import ResponseCorrection

            if (int(model_config["in_channels"]) != 1 or purification.get("resize_to_model", True)):
                raise ValueError("Response correction requires native grayscale diffusion without resizing")
            self.output_correction = ResponseCorrection(correction)
        settings = purification.get("sde", {})
        self.noise_steps = int(purification["noise_steps"])
        self.rounds = int(purification.get("rounds", 1))
        self.N = int(settings.get("N", 1000))
        self.dt = float(settings.get("dt", .001))
        self.epsilon = float(settings.get("epsilon", 1e-5))
        self.gradient_mode = settings.get("gradient", "adjoint")
        self.rand_t = bool(settings.get("rand_t", False))
        self.use_bm = bool(settings.get("use_bm", False))
        self.t_delta = int(settings.get("t_delta", 10))
        if self.N != 1000:
            raise ValueError("Original DiffPure wrapper uses t/1000; preserve N=1000")
        if not 0 <= self.noise_steps < self.N or self.dt <= 0 or not 0 < self.epsilon < 1/self.N:
            raise ValueError("Invalid SDE time range/dt/terminal epsilon")
        if self.rounds != 1:
            raise ValueError("SDE multi-round upstream concatenation needs an explicit decision rule; use rounds=1")
        if self.gradient_mode not in {"adjoint", "direct"}:
            raise ValueError("SDE gradient must be adjoint or direct")
        if self.rand_t and (self.t_delta <= 0 or not 0 < self.noise_steps-self.t_delta < self.noise_steps+self.t_delta <= self.N):
            raise ValueError("Invalid original random-t range")
        self.score_type = settings.get("score_type", "guided_diffusion")
        if self.score_type not in {"guided_diffusion", "score_sde"}:
            raise ValueError("Unknown original score parameterization")
        shape = (int(model_config["in_channels"]), int(model_config["image_size"]), int(model_config["image_size"]))
        cls = original_sde_class()
        if self.score_type == "score_sde":
            if score_utils is None or sde_library is None:
                raise ValueError("score_sde requires its original score model utilities")
            # Original class resolves these globals only for its score_sde branch.
            cls.rvpsde_fn.__globals__.update(mutils=score_utils, sde_lib=sde_library)
        elif not model_config.get("learn_sigma", False):
            raise ValueError("Original guided SDE expects epsilon + learned-variance channels")
        self.rev_vpsde = cls(model=model, score_type=self.score_type,
                            beta_min=float(settings.get("beta_min", .1)),
                            beta_max=float(settings.get("beta_max", 20)), N=self.N, img_shape=shape)

    @property
    def nfe(self):
        # Nominal Euler intervals; torchsde also calls drift for contract checks,
        # and adjoint backward has additional evaluations. This is not total cost.
        return math.ceil((self.noise_steps/self.N-self.epsilon)/self.dt) if self.noise_steps else 0

    def forward(self, x, *, noise=None, brownian_entropy=None):
        if self.noise_steps == 0:
            return x
        if torch.is_grad_enabled():
            return self._forward(x, noise=noise, brownian_entropy=brownian_entropy)
        # BrownianInterval owns cyclic interval/cache references containing GPU
        # tensors. Refcounting alone does not free them after inference; waiting
        # for Python's generation-2 collector can retain many full noise paths.
        # Collect only after the solver frame is gone. Differentiable calls keep
        # their original graph and Brownian state for the adjoint backward.
        try:
            return self._forward(x, noise=noise, brownian_entropy=brownian_entropy)
        finally:
            gc.collect()

    def _forward(self, x, *, noise=None, brownian_entropy=None):
        import torchsde
        original_shape = x.shape
        channels, size = int(self.model_config["in_channels"]), int(self.model_config["image_size"])
        if x.shape[-2:] != (size, size):
            if not self.sampling.get("resize_to_model", True):
                raise ValueError("Original SDE state shape is fixed; resize_to_model is required")
        x0 = prepare_model_input(x, self.model_config)
        levels = self.noise_steps + (np.random.randint(-self.t_delta, self.t_delta) if self.rand_t else 0)
        alpha = (1-self.rev_vpsde.discrete_betas).cumprod(0).to(x)[levels-1]
        noisy = x0*alpha.sqrt() + (torch.randn_like(x0) if noise is None else noise.to(x0))*(1-alpha).sqrt()
        # Match original wrapper: q-time may be jittered but integration t0 uses
        # the configured base t. Default rand_t=False avoids that upstream quirk.
        t0, t1 = 1-self.noise_steps/1000, 1-self.epsilon
        times = torch.linspace(t0, t1, 2, device=x.device, dtype=x.dtype)
        state = noisy.reshape(len(x), -1)
        kwargs = {"method": "euler", "dt": self.dt}
        if self.use_bm or brownian_entropy is not None:
            kwargs["bm"] = torchsde.BrownianInterval(t0=t0, t1=t1, size=state.shape, dtype=x.dtype,
                                                    device=x.device, entropy=brownian_entropy)
        if self.gradient_mode == "adjoint":
            result = torchsde.sdeint_adjoint(self.rev_vpsde, state, times, **kwargs)
        else:
            result = torchsde.sdeint(self.rev_vpsde, state, times, **kwargs)
        output = (result[-1].reshape_as(noisy)+1)/2
        output = restore_model_output(output, original_shape, self.sampling)
        if self.output_correction is not None:
            output = self.output_correction(output, x)
        # Upstream does not clip SDE output. Clipping is an explicit ablation.
        return output.clamp(0, 1) if self.sampling.get("clip_sde_output", False) else output
