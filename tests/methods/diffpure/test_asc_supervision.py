import unittest

import torch
from torch import nn

from advpur.common.config import load_config
from advpur.common.models.upstream import guided_package
from advpur.methods.diffpure.asc_supervision import ASCObjective, paired_noise


def process_for_test():
    _, factory = guided_package()
    return factory.create_gaussian_diffusion(steps=1000, learn_sigma=True)


class ASCObjectiveTests(unittest.TestCase):
    def test_paired_noise_preserves_the_adversarial_noisy_state_and_clean_target(self):
        process = process_for_test()
        clean = torch.full((3, 1, 8, 8), 0.2)
        adversarial = clean + 0.06
        noise = torch.Generator().manual_seed(29)
        gaussian = torch.randn(clean.shape, generator=noise)
        times = torch.tensor([0, 59, 119])
        effective = paired_noise(process, clean, adversarial, gaussian, times)
        noisy = process.q_sample(clean, times, noise=effective)
        torch.testing.assert_close(noisy, process.q_sample(adversarial, times, noise=gaussian))
        restored = process._predict_xstart_from_eps(noisy, times, effective)
        torch.testing.assert_close(restored, clean)

    def test_asc_loss_updates_the_denoiser_through_its_image_prediction(self):
        config = load_config("configs/experiments/diffpure/mstar_asc_sde_train.yaml")
        objective = ASCObjective(config)
        model = nn.Conv2d(1, 2, 1)
        process = process_for_test()
        clean = torch.full((2, 1, 8, 8), 0.6)
        adversarial = clean + 0.02
        target = torch.zeros_like(clean)
        target[:, :, 3, 5] = 1

        def predict(images, timesteps):
            return model(images)

        total, parts = objective(predict, process, (clean, adversarial, target), torch.device("cpu"))
        torch.testing.assert_close(total, parts["diffusion_loss"] + 0.1 * parts["asc_loss"])
        parts["asc_loss"].mean().backward()
        self.assertGreater(float(model.weight.grad[0].abs().sum()), 0)
        self.assertEqual(int(torch.count_nonzero(model.weight.grad[1])), 0)
        self.assertGreater(float(objective.head[0].weight.grad.abs().sum()), 0)
