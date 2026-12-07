"""Per-step low-frequency constraints on grayscale display images."""

import math

import torch

from ...common.models.diffusion import DiffusionPurifier


def frequency_radius(image):
    rows = torch.fft.fftfreq(image.shape[-2], device=image.device, dtype=image.dtype)
    cols = torch.fft.fftfreq(image.shape[-1], device=image.device, dtype=image.dtype)
    return torch.hypot(rows[:, None], cols[None, :])


class FrequencyProjection:
    """Cache the spectrum of the observed image once for each reverse trajectory."""

    def __init__(self, observed, amplitude_cutoff, phase_cutoff, phase_tolerance):
        observed = observed.to(dtype=torch.float64 if observed.dtype == torch.float64 else torch.float32)
        radius = frequency_radius(observed)
        self.amplitude_mask = radius <= amplitude_cutoff
        # DC has a real coefficient and its phase is fixed for nonnegative images.
        self.phase_mask = (radius <= phase_cutoff) & (radius > 0)
        self.phase_tolerance = phase_tolerance
        reference = torch.fft.fft2(observed, norm="ortho")
        self.reference_magnitude = reference.abs()
        # Phase is undefined if a Fourier component is effectively absent.
        self.reference_stable = self.reference_magnitude > 1e-6
        self.reference_direction = torch.where(
            self.reference_stable, reference / self.reference_magnitude.clamp_min(1e-6), 1.0
        )

    def __call__(self, denoised):
        spectrum = torch.fft.fft2(denoised.to(self.reference_magnitude.dtype), norm="ortho")
        magnitude = spectrum.abs()
        stable = magnitude > 1e-6
        direction = torch.where(stable, spectrum / magnitude.clamp_min(1e-6), self.reference_direction)
        # Relative angle follows the short arc across the +/- pi boundary.
        relative_angle = torch.angle(direction * self.reference_direction.conj())
        angle = relative_angle.clamp(-self.phase_tolerance, self.phase_tolerance)
        constrained_direction = self.reference_direction * torch.polar(torch.ones_like(angle), angle)
        project_phase = self.phase_mask & self.reference_stable & stable
        direction = torch.where(project_phase, constrained_direction, direction)
        magnitude = torch.where(self.amplitude_mask, self.reference_magnitude, magnitude)
        projected = torch.where(self.amplitude_mask | project_phase, magnitude * direction, spectrum)
        return torch.fft.ifft2(projected, norm="ortho").real.to(denoised.dtype)


class FrequencyPurifier(DiffusionPurifier):
    def __init__(self, model, process, model_config, sampling):
        super().__init__(model, process, model_config, sampling)
        settings = sampling["frequency_projection"]
        if self.rounds != 1 or self.noise_steps < 1 or sampling.get("resize_to_model", True) or model_config["in_channels"] != 1:
            raise ValueError("Frequency projection requires one native grayscale DDPM/DDIM trajectory")
        self.amplitude_cutoff = float(settings["amplitude_cutoff"])
        self.phase_cutoff = float(settings["phase_cutoff"])
        self.phase_tolerance = float(settings["phase_tolerance"])
        if (not 0 <= self.amplitude_cutoff < 0.5 or not 0 <= self.phase_cutoff < 0.5
                or not 0 <= self.phase_tolerance <= math.pi):
            raise ValueError("Frequency cutoffs must be in [0,0.5); phase tolerance must be in [0,pi]")

    def _denoised_fn(self, observed):
        project = FrequencyProjection(
            (observed + 1) * 0.5, self.amplitude_cutoff, self.phase_cutoff, self.phase_tolerance
        )

        def project_model_prediction(denoised):
            return 2 * project(((denoised + 1) * 0.5).clamp(0, 1)) - 1

        return project_model_prediction
