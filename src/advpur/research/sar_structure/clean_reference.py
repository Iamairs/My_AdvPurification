"""Frozen clean references and bounded late VP-SDE correction for MSTAR."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ...common.artifacts import json_hash
from ...methods.diffpure.sde import SDEPurifier
from .paired_study import save_tensor, tensor_hash
from .paired_trajectory import (
    CorrectedScoreModel, EulerDrive, TrajectoryResidual, entrance_index, euler_states,
    initial_state, output_image, sample_drive,
)
from .response import contrast_kernel


def rms(values):
    return values.flatten(1).square().mean(1).sqrt()


class BoundedResidual(TrajectoryResidual):
    def __init__(self, width, kappa):
        super().__init__(width=width)
        self.kappa = kappa
        self.strength = 1.
        self.telemetry = None

    def forward(self, state, epsilon, time):
        raw = super().forward(state, epsilon, time)
        base_rms = rms(epsilon.detach())
        raw_norm = raw.flatten(1).square().mean(1).clamp_min(1e-16).sqrt()
        cap = self.kappa * base_rms
        # Keep a zero or sub-cap initialization on the identity branch. Dividing
        # the cap by a tiny floored norm and clamping afterward can multiply the
        # zero-initialized final layer's first gradient by millions.
        capped = raw_norm > cap
        factor = torch.where(capped, cap / raw_norm.clamp_min(1e-8), torch.ones_like(raw_norm))
        bounded = raw * (factor * self.strength)[:, None, None, None]
        if self.telemetry is not None:
            self.telemetry.append((base_rms, rms(bounded.detach()), capped.detach()))
        return bounded


def make_corrected(base, settings):
    branch = BoundedResidual(settings['width'], settings['kappa']).to(next(base.model.parameters()).device)
    score = CorrectedScoreModel(base.model, branch, base.noise_steps, settings['interval'])
    return SDEPurifier(score, base.model_config, base.sampling), branch


@dataclass
class ReferenceBatch:
    drive: EulerDrive
    start: int
    prefixes: tuple
    targets: tuple


def reference_trajectory(base, image, drive, start):
    path = euler_states(base, initial_state(base, image, drive.noise), drive)
    return path[start].clone(), output_image(base, path[-1], image.shape)


@torch.no_grad()
def references(base, clean, observed, interval, seed):
    drive = sample_drive(base, clean, seed)
    start = entrance_index(base, drive, interval)
    prefixes, targets = zip(*(reference_trajectory(base, image, drive, start) for image in (clean, observed)))
    return ReferenceBatch(drive, start, prefixes, targets)


def cached_references(folder, identity, base, clean, observed, interval, seed):
    """Cache the original path suffix, paired entrance states and frozen endpoints."""
    identity = {**identity, 'format': 'fixed_clean_reference_v2', 'seed': seed,
                'clean_sha256': tensor_hash(clean), 'observed_sha256': tensor_hash(observed),
                'shape': list(clean.shape), 'dtype': str(clean.dtype)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{json_hash(identity)}.pt'
    fields = ('times', 'increments', 'noise', 'clean_prefix', 'observed_prefix', 'clean_ref', 'observed_ref', 'full_grid')
    if path.is_file():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['identity'] != identity or set(saved['sha256']) != set(fields):
            raise ValueError('Frozen reference cache identity differs')
        values = saved['tensors']
        if any(tensor_hash(values[key]) != saved['sha256'][key] for key in fields):
            raise ValueError('Frozen reference cache content differs')
        drive = EulerDrive(*(values[k].to(clean.device) for k in fields[:3]), seed)
        if not torch.equal(values['times'], values['full_grid'][saved['entrance']:]):
            raise ValueError('Frozen reference cache Euler entrance differs')
        return ReferenceBatch(drive, 0, tuple(values[k].to(clean.device) for k in fields[3:5]),
                              tuple(values[k].to(clean.device) for k in fields[5:7]))
    result = references(base, clean, observed, interval, seed)
    full = result.drive
    suffix = EulerDrive(full.times[result.start:], full.increments[result.start:], full.noise, seed)
    tensors = dict(zip(fields, (suffix.times, suffix.increments, suffix.noise,
                               *result.prefixes, *result.targets, full.times)))
    # The prefix view must be cloned so torch does not serialize its entire parent trajectory.
    tensors = {key: value.detach().cpu().contiguous().clone() for key, value in tensors.items()}
    save_tensor(path, {'identity': identity, 'entrance': result.start, 'full_increment_sha256': tensor_hash(full.increments),
                       'tensors': tensors,
                       'sha256': {key: tensor_hash(value) for key, value in tensors.items()}})
    return ReferenceBatch(suffix, 0, result.prefixes, result.targets)


def endpoint(purifier, prefix, drive, start, shape, *, training=False):
    path = euler_states(purifier, prefix.detach(), drive, start=start, checkpointing=training)
    return output_image(purifier, path[-1], shape)


def roi_bounds(shape, size, offset=None):
    height, width = shape[-2:]
    start = ((height - size) // 2, (width - size) // 2) if offset is None else offset
    y, x = start
    if size < 1 or min(y, x) < 0 or y + size > height or x + size > width:
        raise ValueError('Target ROI must lie within the image')
    return y, y + size, x, x + size


def local_maps(image):
    # Both maps correspond to original pixel coordinates starting at (2, 2).
    contrast = F.conv2d(image, contrast_kernel(image))
    middle = image[..., 2:-2, 2:-2]
    gradients = torch.cat((image[..., 2:-2, 3:-1] - middle,
                           image[..., 3:-1, 2:-2] - middle), dim=1)
    return contrast, gradients


def select_points(strength, bounds, count, radius):
    """Highest positive points, stable row-major tie breaking, spatial suppression."""
    height, width = strength.shape
    y0, y1, x0, x1 = bounds
    allowed = np.zeros_like(strength, dtype=bool)
    allowed[max(0, y0 - 2):max(0, y1 - 2), max(0, x0 - 2):max(0, x1 - 2)] = True
    remaining = np.where(allowed, strength, -np.inf)
    yy, xx = np.ogrid[:height, :width]
    chosen = []
    for _ in range(count):
        y, x = np.unravel_index(remaining.argmax(), remaining.shape)
        if remaining[y, x] <= 1e-6:
            break
        chosen.append(y * width + x)
        remaining[(yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2] = -np.inf
    return chosen


@torch.no_grad()
def local_targets(clean, clean_ref, settings):
    clean_maps = local_maps(clean)
    ref_maps = local_maps(clean_ref)
    bounds = roi_bounds(clean.shape, settings['roi_size'], settings.get('roi_offset'))
    coordinates, coverage = [], []
    for kind, (target, reference) in enumerate(zip(clean_maps, ref_maps)):
        strengths = target[:, 0] if kind == 0 else target.norm(dim=1)
        target_flat, ref_flat = target.flatten(2), reference.flatten(2)
        family, counts = [], []
        for image, strength in enumerate(strengths.cpu().numpy()):
            points = select_points(strength, bounds, settings['max_points'], settings['point_radius'])
            ids = torch.tensor(points, device=clean.device, dtype=torch.long)
            x, b = target_flat[image, :, ids], ref_flat[image, :, ids]
            if kind == 0:
                agree = (b[0] > 0) & ((x[0] - b[0]).abs() <= .5 * x[0].abs() + .005)
            else:
                norms = x.norm(dim=0) * b.norm(dim=0)
                cosine = (x * b).sum(0) / norms.clamp_min(1e-12)
                agree = (norms > 0) & (cosine >= .7) & ((x - b).norm(dim=0) <= .5 * x.norm(dim=0) + .005)
            kept = ids[agree]
            family.append(kept)
            counts.append({'candidates': len(points), 'kept': len(kept)})
        coordinates.append(family)
        coverage.append(counts)
    return clean_maps, coordinates, coverage


def local_loss(outputs, targets, beta=.02):
    target_maps, positions, _ = targets
    per_image = []
    maps = [local_maps(output) for output in outputs]
    for image in range(len(outputs[0])):
        losses = []
        for k, ids_by_image in enumerate(positions):
            ids = ids_by_image[image]
            if len(ids):
                reference = target_maps[k][image].flatten(1)[:, ids]
                losses.extend(F.smooth_l1_loss(m[k][image].flatten(1)[:, ids], reference, beta=beta)
                              for m in maps)
        if losses:
            per_image.append(torch.stack(losses).mean())
    return torch.stack(per_image).mean() if per_image else outputs[0].sum() * 0.


def reconstruction_loss(outputs, target):
    return .5 * (F.mse_loss(outputs[0], target) + F.mse_loss(outputs[1], target))


@torch.no_grad()
def direction_metrics(corrected, observed_ref, clean_ref):
    """Project corrections on the frozen paired contrast in image space."""
    ref = (clean_ref - observed_ref).flatten(1)
    actual = (corrected - observed_ref).flatten(1)
    ref_square = ref.square().mean(1)
    ratio = (ref * actual).mean(1) / ref_square.clamp_min(1e-12)
    perpendicular = (actual - ratio[:, None] * ref).square().mean(1).sqrt()
    missing = ref_square < 1e-6
    return torch.stack((ratio.masked_fill(missing, torch.nan),
                        perpendicular.masked_fill(missing, torch.nan)), dim=1)
