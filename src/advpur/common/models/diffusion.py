from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .upstream import guided_package
from ..artifacts import file_hash
from ..config import resolve_path


def build_diffusion(model_config: dict, device="cpu"):
    unet, factory = guided_package()
    cfg = copy.deepcopy(model_config)
    image_size = int(cfg["image_size"])
    channels = int(cfg["in_channels"])
    attention = tuple(image_size // int(r) for r in cfg["attention_resolutions"])
    model = unet.UNetModel(
        image_size=image_size, in_channels=channels, model_channels=int(cfg["model_channels"]),
        out_channels=channels * (2 if cfg["learn_sigma"] else 1), num_res_blocks=int(cfg["num_res_blocks"]),
        attention_resolutions=attention, channel_mult=tuple(cfg["channel_mult"]), dropout=float(cfg.get("dropout", 0)),
        num_classes=None, use_checkpoint=False, use_fp16=bool(cfg.get("use_fp16", False)), num_heads=int(cfg.get("num_heads", 1)),
        num_head_channels=int(cfg.get("num_head_channels", -1)), use_scale_shift_norm=bool(cfg.get("use_scale_shift_norm", True)),
        resblock_updown=bool(cfg.get("resblock_updown", False)), use_new_attention_order=bool(cfg.get("use_new_attention_order", False)),
    ).to(device)
    if cfg.get("use_fp16", False):
        model.convert_to_fp16()
    process = factory.create_gaussian_diffusion(
        steps=int(cfg["diffusion_steps"]), learn_sigma=bool(cfg["learn_sigma"]), noise_schedule=cfg["noise_schedule"],
        rescale_timesteps=bool(cfg.get("rescale_timesteps", False)),
        rescale_learned_sigmas=bool(cfg.get("rescale_learned_sigmas", False)), timestep_respacing="",
    )
    return model, process


def load_diffusion(config: dict, device="cpu", trainable=False):
    settings = config["diffusion"]
    cfg = copy.deepcopy(settings["model"])
    path = settings.get("checkpoint")
    info = {"path": None, "sha256": None, "untrained": path is None}
    payload = None
    if path:
        path = resolve_path(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        info.update(path=str(path), sha256=file_hash(path))
        if payload.get("format") == "advpur_diffusion_v1":
            expected_manifest = config.get("resources", {}).get("manifest_sha256")
            source_manifest = payload.get("data_fingerprint", {}).get("manifest_sha256")
            if expected_manifest and source_manifest != expected_manifest:
                raise ValueError("Native diffusion prior was trained on another or unrecorded dataset; regenerate it on the current dataset")
            if config["profile"] != "smoke" and payload.get("profile") == "smoke":
                raise ValueError("Smoke checkpoint cannot be used for paper/benchmark experiments")
            if payload["model_config"] != cfg:
                raise ValueError("Diffusion configuration differs from checkpoint; use the training config")
            info.update(source_method=payload.get("method"), profile=payload.get("profile"), source_run=payload.get("run_id"))
    if payload is None and not trainable and not config.get("allow_untrained", False):
        raise FileNotFoundError("diffusion.checkpoint is required. Train first or select explicit smoke configuration.")
    model, process = build_diffusion(cfg, device)
    if payload is not None:
        if payload.get("format") == "advpur_diffusion_v1":
            state = payload["ema_state_dict"] if settings.get("use_ema", True) else payload["state_dict"]
        else:
            # Standard OpenAI guided-diffusion raw state_dict checkpoint.
            state = payload
        model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(trainable)
    return model, process, info


class DiffusionPurifier(nn.Module):
    """Differentiable DDPM/DDIM editing, with the original count/index convention t -> t-1.

    Uses upstream p_sample/p_mean_variance, rather than an approximate hand-written DDPM.
    Gradient checkpointing is restricted to the deterministic noise network; sampler RNG
    stays outside that recomputation. Frozen parameters still allow input gradients.
    """
    def __init__(self, model, process, model_config: dict, sampling: dict):
        super().__init__()
        self.model, self.process = model, process
        self.model_config, self.sampling = copy.deepcopy(model_config), copy.deepcopy(sampling)
        self.noise_steps = int(sampling["noise_steps"])
        self.rounds = int(sampling.get("rounds", 1))
        self.sampler = sampling.get("sampler", "ddpm")
        self.steps = int(sampling.get("sampling_steps", self.noise_steps))
        if not 0 <= self.noise_steps <= process.num_timesteps or self.rounds < 1:
            raise ValueError("Invalid purification noise_steps/rounds")
        if self.sampler not in {"ddpm", "ddim"}:
            raise ValueError(f"Unsupported sampler {self.sampler}")
        if self.sampler == "ddpm" and self.steps != self.noise_steps:
            raise ValueError("DDPM uses all reverse steps; choose DDIM explicitly for accelerated sampling")
        if self.noise_steps and not 1 <= self.steps <= self.noise_steps:
            raise ValueError("sampling_steps must lie in [1,noise_steps]")

    @property
    def nfe(self):
        return self.rounds * self.steps if self.noise_steps else 0

    def noise_model(self, x, t, **kwargs):
        if self.sampling.get("gradient_checkpointing", True) and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(lambda a, b: self.model(a, b, **kwargs), x, t, use_reentrant=False, preserve_rng_state=True)
        return self.model(x, t, **kwargs)

    def _reverse(self, x):
        if self.sampler == "ddpm":
            for i in reversed(range(self.noise_steps)):
                t = torch.full((len(x),), i, device=x.device, dtype=torch.long)
                x = self.process.p_sample(self.noise_model, x, t, clip_denoised=True)["sample"]
            return x
        times = torch.linspace(0, self.noise_steps - 1, self.steps).round().long().unique().tolist()
        if self.steps == 1:
            times = [self.noise_steps - 1]
        for index in reversed(range(len(times))):
            i = times[index]
            previous = times[index - 1] if index else -1
            t = torch.full((len(x),), i, device=x.device, dtype=torch.long)
            pred = self.process.p_mean_variance(self.noise_model, x, t, clip_denoised=True)["pred_xstart"]
            a = float(self.process.alphas_cumprod[i])
            ap = float(self.process.alphas_cumprod[previous]) if previous >= 0 else 1.0
            eps = (x - math.sqrt(a) * pred) / math.sqrt(1 - a)
            eta = float(self.sampling.get("ddim_eta", 0))
            sigma = eta * math.sqrt(max(0.0, (1-ap)/(1-a)*(1-a/ap)))
            x = math.sqrt(ap) * pred + math.sqrt(max(0.0, 1-ap-sigma*sigma)) * eps
            if sigma:
                x = x + sigma * torch.randn_like(x)
        return x

    def forward(self, x):
        if self.noise_steps == 0:
            return x
        original_size = x.shape[-2:]
        size = int(self.model_config["image_size"])
        channels = int(self.model_config["in_channels"])
        if x.shape[1] == 1 and channels == 3:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] != channels:
            raise ValueError("Diffusion/input channel mismatch")
        resized = original_size != (size, size) and self.sampling.get("resize_to_model", True)
        if resized:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x = x * 2 - 1
        for _ in range(self.rounds):
            t = torch.full((len(x),), self.noise_steps - 1, device=x.device, dtype=torch.long)
            x = self._reverse(self.process.q_sample(x, t))
        x = (x + 1) * 0.5
        if channels == 3:
            if self.sampling.get("gray_output", "first") == "first":
                x = x[:, :1]
            else:
                x = x.mean(1, keepdim=True)
        if resized:
            x = F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)
        return x.clamp(0, 1)
