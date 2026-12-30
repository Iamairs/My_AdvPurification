"""One pretrained score model shared by the first estimate, DDIM and reverse VP-SDE."""
from __future__ import annotations

import torch

from .....common.models.diffusion import DiffusionPurifier
from .....methods.diffpure import score_model, sde
from ... import layer_guidance, trajectory_reference as tr
from ...reference_mechanism.ablation import estimate
from ...shared_restore.shared import SharedRestore


def samplers(cfg, master, level):
    plan = cfg["cifar_levels"]
    if level not in plan["levels"]:
        raise ValueError("Unknown noise level")
    ddim = DiffusionPurifier(master.model, master.process, master.model_config,
                             dict(master.sampling, noise_steps=level, sampling_steps=min(level, plan["ddim_steps"])))
    settings = dict(cfg["purification"], noise_steps=level, sampling_steps=level)
    utils, library = score_model.original_score_modules(cfg["diffusion"]["score_sde"]["ops_backend"])
    original = sde.SDEPurifier(master.model.net, master.model_config, settings, utils, library)
    if (original.N != 1000 or original.dt != .001 or original.rand_t or original.epsilon != 1.e-5
            or original.score_type != "score_sde" or original.nfe != level or original.rounds != 1
            or original.gradient_mode != "adjoint" or settings["clip_sde_output"]
            or ddim.sampler != "ddim" or ddim.sampling["ddim_eta"] != 0 or ddim.rounds != 1
            or original.rev_vpsde.model is not ddim.model.net):
        raise ValueError("Modified DiffPure baseline or not sharing the same VP weights")
    # Same discrete VP forward schedule, up to float32 accumulation in the original SDE wrapper.
    torch.testing.assert_close(original.rev_vpsde.alphas_cumprod[:level].double(),
                               torch.as_tensor(master.process.alphas_cumprod[:level]), rtol=1.e-6, atol=0)
    return ddim.eval().requires_grad_(False), original.eval().requires_grad_(False)


def strengths(steps):
    """The B3 schedule on 20 steps, keeping a total nominal budget of 6/255 on short paths."""
    if steps < 1:
        raise ValueError("Positive number of DDIM steps required")
    n = min(10, steps)
    return [0.]*(steps-n) + [6./n]*n


class LevelRestore(SharedRestore):
    def __init__(self, ddim, original, classifier, reader):
        t = ddim.noise_steps
        if original.noise_steps != t:
            raise ValueError("The matched reference and both generators must begin at the same level")
        super().__init__(ddim, classifier, reader, t, t)
        self.original = original

    def observe_at(self, x, noise, q, e, reader):
        """Expose the one-draw image, raw deep features and the regression on the same draw."""
        pur = self.purifier
        first = estimate(pur.process, pur.noise_model, x, noise, q, e)
        stats, deep = tr.responses(self.classifier, first)
        return first, deep, reader(stats)

    def at_steps(self, steps):
        """Vary only the DDIM grid, leaving the noising distribution and predictor unchanged."""
        p = self.purifier
        sampler = DiffusionPurifier(p.model, p.process, p.model_config, dict(p.sampling, sampling_steps=steps))
        return LevelRestore(sampler, self.original, self.classifier, self.reader).eval().requires_grad_(False)

    def features(self, x, noise, alternate=None):
        q, e, reader = (self.actual, self.condition, self.reader) if alternate is None else alternate
        first, deep, single = self.observe_at(x, noise, q, e, reader)
        _, negative, other = self.observe_at(x, -noise, q, e, reader)
        return first, dict(pair=(deep+negative)*.5, single=single, target=(single+other)*.5)

    def generate(self, x, noise, *, target=None, verify_first=None):
        pur = self.purifier
        if noise.shape != x.shape:
            raise ValueError("Missing matched noise")
        t = torch.full((len(x),), pur.noise_steps-1, device=x.device, dtype=torch.long)
        initial = pur.process.q_sample(2*x-1, t, noise=noise)
        amounts = strengths(pur.steps)
        index = 0

        def callback(pred):
            nonlocal index
            amount = amounts[index]
            if not index and verify_first is not None:
                torch.testing.assert_close(((pred+1)*.5).clamp(0, 1), verify_first, atol=0, rtol=0)
            index += 1
            if target is None or not amount:
                return pred
            # Clone so the partial derivative used in the inner step holds the reference fixed.
            img = ((pred+1)*.5).clamp(0, 1)
            moved = layer_guidance.steer(self.classifier, img.clone(), target, img.new_ones(len(img)), amount)
            return 2*moved-1

        result = pur._reverse(initial, denoised_fn=callback)
        if index != pur.steps:
            raise ValueError("Incomplete DDIM trajectory")
        return ((result+1)*.5).clamp(0, 1)

    def classic(self, x, noise, entropy):
        # The upstream solver returns unbounded pixels. Clip only at the [0,1] classifier interface.
        raw = self.original(x, noise=noise, brownian_entropy=entropy)
        clipped = raw.clamp(0, 1)
        return clipped, (raw != clipped).float().flatten(1).mean(1)

    def forward(self, x, noise=None, *, mode="guided", entropy=None):
        """Differentiable paths for the image outputs. No clean images or labels are arguments."""
        noise = torch.randn_like(x) if noise is None else noise
        if mode == "ddim":
            return self.generate(x, noise)
        if mode == "sde":
            return self.classic(x, noise, entropy)[0]
        if mode == "first":
            return self.observe(x, noise)[0]
        _, features = self.features(x, noise)
        if mode == "inside":
            return self.generate(x, noise, target=features["target"])
        if mode == "sde_guided":
            return self.correct(self.classic(x, noise, entropy)[0], features["target"])
        target = {"guided": "target", "single_guided": "single", "pair_guided": "pair"}
        if mode not in target:
            raise ValueError("Unknown image route")
        return self.correct(self.generate(x, noise), features[target[mode]])
