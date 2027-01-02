import pytest
import torch
from advpur.research.diffpure.paired_displacement import cifar_texture as rgb, mechanism as m


def images():
    return torch.rand(3, 2, 3, 32, 32, generator=torch.Generator().manual_seed(7))


def test_per_channel_and_sample():
    p, n, r = images()
    actual = rgb.combine(p, n, r)
    for k in ("variance", "adaptive", "middle"):
        for channel in range(3):
            mono = [x[:1, channel : channel + 1] for x in (p, n, r)]
            torch.testing.assert_close(actual[k][:1, channel : channel + 1], rgb.combine(*mono)[k])
        assert actual[k].min() >= 0 and actual[k].max() <= 1
    mu, var = m.target(p, n)
    torch.testing.assert_close(var, 0.5 * (m.moments(p)[1] + m.moments(n)[1]), atol=1.0e-6, rtol=0.0)
    torch.testing.assert_close(
        actual["variance"], m.project(0.5 * (p + n), mu, var), atol=2.0e-6, rtol=0.0
    )


@pytest.mark.parametrize("method", ["variance", "adaptive", "middle"])
def test_flat_images_and_gradients(method):
    p, n, r = images()
    p.requires_grad_()
    out = rgb.combine(p, n, r)[method]
    grad = torch.autograd.grad(out.square().mean(), p)[0]
    assert grad.isfinite().all() and grad.norm() > 0
    x = torch.full_like(p, 0.5)
    torch.testing.assert_close(rgb.combine(x, x, x)[method], x)


def test_midpoint_and_shape():
    class Pur:
        sampler = "ddim"
        steps = 20
        sampling = {"ddim_eta": 0}

    pur = Pur()
    for level, mid in [(70, 36), (100, 52), (120, 63)]:
        pur.noise_steps = level
        assert rgb.grid(pur)[9] == mid
    pur.steps = 10
    with pytest.raises(ValueError):
        rgb.grid(pur)
    with pytest.raises(ValueError):
        rgb.paths(pur, torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32))
