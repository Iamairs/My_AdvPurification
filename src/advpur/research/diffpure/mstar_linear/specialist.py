"""Separate clean-feature regressors for the three other released classifiers."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ....common.artifacts import file_hash
from ....common.config import load_config
from ....common.models import mstar
from ....common.models.classifier import load_classifier
from ..trajectory_reference import moments
from ..reference_mechanism.ablation import estimate
from . import readout, resources

# Observation width, input width of the frozen final classification layer.
DIMS = {"mobilenet_v1": (2048, 1024), "vgg19": (1024, 4096), "vit_tiny_patch16": (576, 192)}
FOLDER = "specialists_v1"


def classifier_settings(key):
    if key not in DIMS:
        raise ValueError("Expected one independent MSTAR classifier")
    overlay = f"configs/classifiers/mstar_linear_{key}.yaml"
    settings = load_config(resources.CONFIG, overlays=[overlay])["classifier"]
    if settings["name"] != key:
        raise ValueError("Incorrect specialist classifier settings")
    return settings


def classifier_for(key, train, device):
    settings = classifier_settings(key)
    classifier, info = load_classifier(settings["checkpoint"], device, train["classes"],
                                       expected_data=train, settings=settings)
    if (info["sha256"] != settings["sha256"] or info["dataset_manifest_sha256"] != resources.MANIFEST
            or classifier.training or any(p.requires_grad for p in classifier.parameters())):
        raise ValueError("Expected the matching frozen classifier")
    return classifier, info


def features(key, classifier, images):
    """Return descriptor and the exact vector consumed by the classifier's final linear layer."""
    m = classifier.backbone
    x = classifier.normalize(images)
    if key == "mobilenet_v1":
        h = x
        for i in range(len(m)-3):
            h = m[i](h)
        stats = moments(h)
        deep = m[-2](m[-3](h))
    elif key == "vgg19":
        h = m.features(x)
        if h.shape[1:] != (512, 4, 4) or m.avgpool.output_size != (4, 4):
            raise ValueError("Expected the VGG-19 native 4x4 map")
        stats = moments(h)
        # Pooling a 4x4 map to 4x4 is the identity. Keep its backward deterministic on CUDA.
        deep = h.flatten(1)
        for i in range(len(m.classifier)-1):
            deep = m.classifier[i](deep)
    elif key == "vit_tiny_patch16":
        # Higher-order differentiation of image correction needs a differentiable attention backward.
        with sdpa_kernel(SDPBackend.MATH):
            tokens = m.forward_features(x)
            if tokens.shape[1:] != (65, 192) or m.num_prefix_tokens != 1:
                raise ValueError("Expected one class token and 64 patch tokens")
            deep = m.forward_head(tokens, pre_logits=True)
            stats = torch.cat([deep, moments(tokens[:, 1:].transpose(1, 2))], 1)
    else:
        raise ValueError("No independent feature protocol for this classifier")
    if (stats.shape[1], deep.shape[1]) != DIMS[key] or classifier.training:
        raise ValueError("Unexpected classifier representation or training mode")
    return stats, deep


def logits(key, classifier, deep):
    m = classifier.backbone
    if key == "mobilenet_v1":
        return m[-1](deep)
    if key == "vgg19":
        return m.classifier[-1](deep)
    if key == "vit_tiny_patch16":
        return m.head(deep)
    raise ValueError("Unknown classifier head")


def identity(cfg, key, train, checkpoint):
    if (train["split"] != "train" or train["count"] != resources.COUNTS["train"]
            or train["manifest_sha256"] != resources.MANIFEST or cfg["profile"] != "benchmark"):
        raise ValueError("Specialists use the complete clean linear training split only")
    binding = readout.reader_identity(cfg, {k: v for k, v in train.items() if k != "root"}, checkpoint)
    binding.update(classifier=classifier_settings(key)["sha256"], guide=key, descriptor_dims=list(DIMS[key]),
                   adapter=file_hash(__file__), backbone=file_hash(mstar.__file__))
    return binding


class SpecialistRestore(readout.LinearRestore):
    """Keep the shared generator and the 10-step correction, using one frozen classifier's feature space."""

    def __init__(self, purifier, classifier, reader, key, actual=100, condition=180):
        super().__init__(purifier, classifier, reader, actual, condition)
        self.key = key

    def predict(self, first):
        return self.reader(features(self.key, self.classifier, first)[0])

    def observe(self, x, noise):
        first = estimate(self.purifier.process, self.purifier.noise_model, x, noise, self.actual, self.condition)
        return first, self.predict(first)

    def reference(self, images, noise):
        return self.observe(images, noise)[1]

    def correct(self, base, target):
        outer = torch.is_grad_enabled()
        z = base
        for _ in range(10):
            with torch.enable_grad():
                state = z if z.requires_grad else z.detach().requires_grad_()
                deep = features(self.key, self.classifier, state)[1]
                loss = (F.normalize(deep, eps=1e-8)-F.normalize(target, eps=1e-8)).square().sum()
                grad = torch.autograd.grad(loss, state, create_graph=outer)[0]
                scale = (grad.square().mean((1, 2, 3), keepdim=True)+1e-14).sqrt()
                updated = (state-(.6/255)*torch.tanh(grad/scale)).clamp(0, 1)
            z = updated if outer else updated.detach()
        return z
