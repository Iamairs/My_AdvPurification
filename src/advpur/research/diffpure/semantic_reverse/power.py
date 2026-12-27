"""Spectral controls on real display images, unrelated to the original SAR phase."""
import torch


def combine(magnitude, reference):
    """Match the magnitude with minimum Euclidean change from reference."""
    if magnitude.shape != reference.shape or not reference.is_complex() or magnitude.is_complex():
        raise ValueError("Expected registered magnitude and complex reference")
    # Real input spectra have conjugate symmetry. The phase at a zero equals 0 by convention.
    unit = torch.where(reference.abs() > 0, reference/reference.abs().clamp_min(1e-30),
                       torch.ones_like(reference))
    return torch.fft.irfft2(magnitude*unit, s=(reference.size(-2), (reference.size(-1)-1)*2), norm="ortho")


def controls(first, mean, raw):
    if (first.ndim != 4 or first.shape != mean.shape or first.shape != raw.shape
            or first.size(-1) % 2 or first.size(1) != 1):
        raise ValueError("Expected a grayscale registered pair of even width")
    m, d, x = torch.fft.rfft2(torch.cat((mean, first-mean, raw), dim=0).double(), norm="ortho").chunk(3)
    power = (m.abs().square()+d.abs().square()).sqrt()
    choices = {"rms_mean": (power, m), "raw_mean": (x.abs(), m), "rms_raw": (power, x),
               "mean_raw": (m.abs(), x)}
    return {k: combine(a, z).to(raw.dtype) for k, (a, z) in choices.items()}
