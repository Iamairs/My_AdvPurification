from __future__ import annotations

import copy
import importlib
import importlib.util
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from ..artifacts import file_hash, json_hash
from ..config import resolve_path
from . import mstar

LEGACY = "torchvision_resnet18_gray_mstar"
MSTAR_ARCHITECTURES = mstar.ARCHITECTURES | {LEGACY}


def base_classifier_path(config):
    return config.get('base_classifier', {}).get('checkpoint') or config['classifier'].get('base_checkpoint') or config['paths']['base_classifier']


def classifier_identity(info):
    return json_hash({key: info[key] for key in ('sha256', 'architecture', 'model_spec', 'mean', 'std', 'classes', 'factory_sha256') if key in info})


def factory_fingerprint(spec):
    if spec.get('architecture') != 'python':
        return None
    module_name = spec['factory'].rsplit(':', 1)[0]
    path = resolve_path(module_name) if module_name.endswith('.py') else getattr(importlib.import_module(module_name), '__file__', None)
    if path is None:
        raise ValueError('Custom factory requires an inspectable source file for experiment provenance')
    # Normalize text newlines so Git's cross-platform checkout does not change identity.
    return hashlib.sha256(resolve_path(path).read_text(encoding='utf-8').encode('utf-8')).hexdigest()


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        mean, std = torch.as_tensor(mean, dtype=torch.float32).flatten(), torch.as_tensor(std, dtype=torch.float32).flatten()
        if mean.numel() != std.numel() or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Invalid normalization mean/std")
        self.register_buffer("mean", mean.reshape(1, -1, 1, 1))
        self.register_buffer("std", std.reshape(1, -1, 1, 1))

    def forward(self, x):
        if x.shape[1] != self.mean.shape[1]:
            raise ValueError("Normalization channels differ from classifier input")
        return (x-self.mean.to(x))/self.std.to(x)


def build_backbone(spec, classes):
    architecture = spec.get("architecture", LEGACY)
    channels = int(spec.get("in_channels", 1 if architecture in MSTAR_ARCHITECTURES else 3))
    kwargs = copy.deepcopy(spec.get("model_kwargs", {}))
    if architecture in mstar.ARCHITECTURES:
        if channels != 1 or kwargs:
            raise ValueError("Packaged MSTAR classifiers require one channel and fixed architecture")
        return mstar.build_backbone(architecture, classes, spec.get("image_size", 128))
    if architecture == "python":
        target = spec["factory"]
        module_name, symbol = target.rsplit(":", 1)
        if module_name.endswith('.py'):
            path = resolve_path(module_name)
            loader = importlib.util.spec_from_file_location('_advpur_external_'+file_hash(path)[:12], path)
            module = importlib.util.module_from_spec(loader)
            loader.loader.exec_module(module)
        else:
            module = importlib.import_module(module_name)
        # Custom factories receive only explicitly configured kwargs.
        backbone = getattr(module, symbol)(**kwargs)
        if not isinstance(backbone, nn.Module):
            raise TypeError("Classifier factory must return torch.nn.Module")
        return backbone
    name = 'resnet18' if architecture in {LEGACY, 'cifar_resnet18'} else architecture
    if name not in {'resnet18', 'resnet34', 'resnet50', 'wide_resnet50_2'}:
        raise ValueError(f"Unsupported classifier architecture {architecture}; use a registered ResNet or python factory")
    if 'weights' in kwargs or 'num_classes' in kwargs:
        raise ValueError("Set classifier checkpoint and class_names explicitly; model_kwargs cannot override weights/num_classes")
    backbone = getattr(models, name)(weights=None, num_classes=classes, **kwargs)
    stem = spec.get('stem', 'cifar' if architecture == 'cifar_resnet18' else 'standard')
    if stem == 'cifar':
        backbone.conv1 = nn.Conv2d(channels, 64, 3, 1, 1, bias=False)
        backbone.maxpool = nn.Identity()
    elif stem == 'standard':
        if channels != 3:
            backbone.conv1 = nn.Conv2d(channels, 64, 7, 2, 3, bias=False)
    else:
        raise ValueError('Classifier stem must be standard or cifar')
    return backbone


class ImageClassifier(nn.Module):
    def __init__(self, spec, classes, mean, std):
        super().__init__()
        self.model_spec = copy.deepcopy(spec)
        self.num_classes = classes
        self.channels = int(spec.get('in_channels', 1 if spec.get('architecture') in MSTAR_ARCHITECTURES else 3))
        self.image_size = spec.get('image_size')
        self.normalize = Normalize(mean, std)
        if self.normalize.mean.numel() != self.channels:
            raise ValueError('Normalization must specify one mean/std per classifier channel')
        self.backbone = build_backbone(spec, classes)
        self.factory_sha256 = factory_fingerprint(spec)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError('Classifier input must be BCHW with its configured channel count')
        if self.image_size and x.shape[-2:] != (self.image_size, self.image_size):
            if not self.model_spec.get('resize_input', False):
                raise ValueError('Classifier input size differs; explicitly enable classifier.resize_input')
            x = F.interpolate(x, (self.image_size, self.image_size), mode='bilinear', align_corners=False)
        logits = self.backbone(self.normalize(x))
        if not isinstance(logits, torch.Tensor) or logits.shape != (len(x), self.num_classes):
            raise ValueError('Classifier must return B x num_classes logits in the configured class order')
        return logits


class MstarClassifier(ImageClassifier):
    def __init__(self, classes: int, mean: float, std: float):
        super().__init__({'architecture': LEGACY, 'in_channels': 1}, classes, mean, std)


def classifier_spec(settings):
    keys = ('architecture', 'in_channels', 'image_size', 'resize_input', 'stem', 'model_kwargs', 'factory', 'normalization_location')
    spec = {key: copy.deepcopy(settings[key]) for key in keys if key in settings}
    spec.setdefault('architecture', LEGACY)
    spec.setdefault('in_channels', 1 if spec['architecture'] in MSTAR_ARCHITECTURES else 3)
    return spec


def create_classifier(settings, classes):
    spec = classifier_spec(settings)
    normalization = settings.get('normalization')
    if not normalization:
        raise ValueError('A new classifier requires explicit normalization mean/std or location=backbone')
    location = normalization.get('location', 'wrapper')
    if location not in {'wrapper', 'backbone'}:
        raise ValueError('Normalization location must be wrapper or backbone')
    spec['normalization_location'] = location
    channels = spec['in_channels']
    if location == 'backbone':
        if normalization.get('mean') is not None or normalization.get('std') is not None:
            raise ValueError('Backbone already normalizes; omit wrapper mean/std to avoid double normalization')
        mean, std = [0.]*channels, [1.]*channels
    else:
        mean, std = normalization['mean'], normalization['std']
    return ImageClassifier(spec, len(classes), mean, std)


def fresh_classifier_like(model, classes):
    return ImageClassifier(model.model_spec, len(classes), model.normalize.mean.flatten(), model.normalize.std.flatten())


def _numbers(tensor):
    values = tensor.detach().cpu().flatten().tolist()
    return values[0] if len(values) == 1 else values


def load_classifier(path, device="cpu", expected_classes=None, trainable=False, expected_data=None, settings=None):
    path = resolve_path(path)
    notice = path.with_suffix('.data_quality_notice.json')
    if notice.is_file() and json.loads(notice.read_text(encoding='utf-8')).get('status') == 'retracted':
        raise ValueError(f'Classifier was retracted after data decoding repair: {path.name}')
    digest = file_hash(path)
    settings = settings or {}
    if settings.get('sha256') and settings['sha256'] != digest:
        raise ValueError('Classifier checkpoint SHA256 differs')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    native = isinstance(payload, dict) and (payload.get('architecture') in MSTAR_ARCHITECTURES
                                          or payload.get('format') in {'advpur_classifier_v1', 'advpur_classifier_v2'})
    if native:
        if expected_data:
            if expected_data.get('manifest_sha256') and payload.get('dataset_manifest_sha256') != expected_data['manifest_sha256']:
                raise ValueError('Classifier and dataset manifest differ; regenerate the classifier on the current dataset')
            if expected_data.get('dataset_version') and payload.get('dataset_version') != expected_data['dataset_version']:
                raise ValueError('Classifier dataset version differs from input dataset')
        classes = payload['class_names']
        if payload.get('class_to_index') != {c: i for i, c in enumerate(classes)}:
            raise ValueError('Checkpoint class index mapping is inconsistent')
        spec = payload.get('model_spec', {'architecture': payload.get('architecture', LEGACY),
                                          'in_channels': 1, 'image_size': payload['image_size']})
        if settings.get('architecture') and settings['architecture'] != spec['architecture']:
            raise ValueError('Configured classifier architecture differs from native checkpoint')
        defaults = {'in_channels': 1 if spec['architecture'] in MSTAR_ARCHITECTURES else 3, 'image_size': None,
                    'resize_input': False, 'stem': 'cifar' if spec['architecture'] == 'cifar_resnet18' else 'standard', 'model_kwargs': {}}
        for key in ('in_channels', 'image_size', 'resize_input', 'stem', 'model_kwargs', 'factory'):
            if key in settings and settings[key] != spec.get(key, defaults.get(key)):
                raise ValueError(f'Configured classifier {key} differs from native checkpoint')
        model = ImageClassifier(spec, len(classes), payload['normalization_mean'], payload['normalization_std'])
        if payload.get('factory_sha256') and payload['factory_sha256'] != model.factory_sha256:
            raise ValueError('Custom classifier factory source changed since checkpoint training')
        if settings.get('normalization'):
            spec_requested = classifier_spec(settings)
            normalization = settings['normalization']
            spec_requested['normalization_location'] = normalization.get('location', 'wrapper')
            if spec_requested['normalization_location'] == 'backbone':
                if normalization.get('mean') is not None or normalization.get('std') is not None:
                    raise ValueError('Backbone normalization cannot also specify wrapper mean/std')
                requested_normalize = Normalize([0.]*model.channels, [1.]*model.channels)
            else:
                requested_normalize = Normalize(normalization['mean'], normalization['std'])
            if spec_requested != model.model_spec or not torch.equal(requested_normalize.mean, model.normalize.mean) or not torch.equal(requested_normalize.std, model.normalize.std):
                raise ValueError('Configured model/preprocessing differs from native checkpoint')
        state = payload['state_dict']
        profile = payload.get('profile', 'imported_existing')
    else:
        classes = settings.get('class_names')
        if not classes or not settings.get('provenance'):
            raise ValueError('External checkpoints require explicit class_names, provenance and normalization configuration')
        provenance = settings['provenance']
        if not isinstance(provenance, dict) or not provenance.get('source') or not provenance.get('dataset_version'):
            raise ValueError('External provenance requires source and dataset_version')
        if expected_data and expected_data.get('dataset_version') != provenance['dataset_version']:
            raise ValueError('External classifier was configured for a different dataset version')
        model = create_classifier(settings, classes)
        key = settings.get('state_key')
        if key:
            state = payload
            for part in key.split('.'): state = state[part]
        elif isinstance(payload, dict) and 'state_dict' in payload:
            state = payload['state_dict']
        else:
            state = payload
        profile = 'external_pretrained'
    if expected_classes is not None and list(classes) != list(expected_classes):
        raise ValueError('Checkpoint class order does not match data')
    prefix = settings.get('strip_prefix', '')
    if prefix and not native:
        if not all(key.startswith(prefix) for key in state):
            raise ValueError('Not all checkpoint keys have configured strip_prefix')
        state = {key[len(prefix):]: value for key, value in state.items()}
    model.backbone.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(trainable)
    return model, {'path': str(path), 'sha256': digest, 'classes': list(classes), 'architecture': model.model_spec['architecture'],
                   'model_spec': model.model_spec, 'mean': _numbers(model.normalize.mean), 'std': _numbers(model.normalize.std),
                   'factory_sha256': model.factory_sha256,
                   'image_size': model.image_size, 'in_channels': model.channels, 'profile': profile,
                   'source_run': payload.get('run_id') if native else None,
                   'dataset_version': payload.get('dataset_version') if native else settings['provenance']['dataset_version'],
                   'dataset_manifest_sha256': payload.get('dataset_manifest_sha256') if native else None,
                   'provenance': settings.get('provenance'), 'normalization_location': model.model_spec.get('normalization_location', 'wrapper')}


def classifier_payload(model, classes, config, **extra):
    data = extra.get('data_fingerprint') or {}
    return {'format': 'advpur_classifier_v2', 'architecture': model.model_spec['architecture'], 'model_spec': model.model_spec,
            'factory_sha256': model.factory_sha256,
            'state_dict': model.backbone.state_dict(), 'class_names': list(classes), 'class_to_index': {c: i for i, c in enumerate(classes)},
            'normalization_mean': _numbers(model.normalize.mean), 'normalization_std': _numbers(model.normalize.std),
            'image_size': config['dataset']['image_size'],
            'dataset_version': data.get('dataset_version', config.get('dataset', {}).get('version')),
            'dataset_manifest_sha256': data.get('manifest_sha256', config.get('resources', {}).get('manifest_sha256')),
            'profile': config['profile'], 'method': config['method'], **extra}
