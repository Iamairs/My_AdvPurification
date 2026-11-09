"""Differentiable model-space adapters; restore the input channel count, including RGB."""
import torch
from torch.nn import functional as F


def prepare_model_input(x, model_config, resize=True):
    if x.ndim != 4 or x.shape[1] not in {1, 3}:
        raise ValueError('Model input must be BCHW grayscale or RGB')
    channels, size = int(model_config['in_channels']), int(model_config['image_size'])
    if x.shape[1] == 1 and channels == 3:
        x = x.repeat(1, 3, 1, 1)
    elif x.shape[1] != channels:
        raise ValueError('Input/model channels differ; RGB cannot silently become grayscale')
    if resize and x.shape[-2:] != (size, size):
        x = F.interpolate(x, (size, size), mode='bilinear', align_corners=False)
    return x*2-1


def restore_model_output(x, shape, settings):
    channels, height, width = shape[1:]
    if x.shape[1] != channels:
        if channels != 1 or x.shape[1] != 3:
            raise ValueError('Purifier output cannot be restored to input channel count')
        mode = settings.get('gray_output', 'first')
        if mode == 'first': x = x[:, :1]
        elif mode == 'mean': x = x.mean(1, keepdim=True)
        else: raise ValueError('gray_output must be first or mean')
    if x.shape[-2:] != (height, width):
        x = F.interpolate(x, (height, width), mode='bilinear', align_corners=False)
    return x
