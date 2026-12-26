import unittest

import torch
from torch import nn
from torch.nn import functional as F

from advpur.research.diffpure.shared_restore import spatial


class MiniBackbone(nn.Module):
    """Match the two feature strides without any training or cached models."""

    def __init__(self):
        super().__init__()
        self.output_blocks = nn.Conv2d(448, 2, 1)
        self.out = nn.Identity()
        self.stem = nn.Conv2d(1, 256, 1)


class TinyBase(nn.Module):
    feedback, low, high, actual = True, 16, 180, 100
    radius, sigma = 8/255, .03

    def __init__(self):
        super().__init__()
        self.backbone = MiniBackbone()

    def state(self, image, level, noise=None, actual=None):
        return image if noise is None else image+.15*noise, level

    def encode(self, image, level):
        z = self.backbone.stem(F.avg_pool2d(image, 8)).tanh()
        return F.avg_pool2d(z, 2), level, [z[:, :192], z[:, :192]+.1]

    def vector(self, h):
        return h.mean((2, 3))

    def decode(self, h, embedding, skips, hint):
        z = torch.cat([h+.1*hint[:, :, None, None], F.avg_pool2d(skips[-1], 2)], 1)
        return F.interpolate(self.backbone.output_blocks(z), scale_factor=16, mode="nearest")


class TestSpatialControls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(827)
        self.low = torch.randn(2, 256, 8, 8)
        self.high = torch.randn_like(self.low)

    def test_registered_comparisons_and_controls(self):
        low, high = self.low, self.high
        delta = high-low
        for mode, value in (("low", low), ("high", high), ("delta", delta)):
            torch.testing.assert_close(spatial.condition(low, high, mode), value)
            torch.testing.assert_close(spatial.condition(low, high, mode, "roll"),
                                       value.roll((4, 4), (2, 3)))
            self.assertIsNone(spatial.condition(low, high, mode, "off"))
        for mode in ("continue", "supervise"):
            self.assertIsNone(spatial.condition(low, high, mode))
        torch.testing.assert_close(spatial.condition(low, high, "mean"),
                                   spatial.condition(low, high, "delta", "mean"))
        with self.assertRaises(ValueError):
            spatial.condition(low, high, "other")
        with self.assertRaises(ValueError):
            spatial.condition(low, high[1:], "delta")
        with self.assertRaises(ValueError):
            spatial.condition(low, high, "low", "swap")

    def test_group_norm_has_no_batch_or_global_position_dependency(self):
        direct = spatial.normalize(self.low)
        torch.testing.assert_close(direct[1:], spatial.normalize(self.low[1:]))
        torch.testing.assert_close(direct.roll(3, -1), spatial.normalize(self.low.roll(3, -1)))
        torch.testing.assert_close(spatial.normalize(self.low*0), self.low*0)
        with self.assertRaises(ValueError):
            spatial.normalize(self.low, 0)
        with self.assertRaises(ValueError):
            spatial.normalize(self.low, 13)

    def build(self, mode):
        pair = torch.randn(256, 448, 1, 1)/21, torch.randn(256)
        return spatial.SpatialCondition(TinyBase(), pair, pair, mode).train_decoder()

    def test_deterministic_resize_forward_and_adjoint(self):
        model = self.build("high")
        x = self.low.requires_grad_()
        a = spatial.expand_grid(x, model.interp)
        b = F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
        torch.testing.assert_close(a, b)
        w = torch.randn_like(a)
        torch.testing.assert_close(torch.autograd.grad(a, x, w)[0], torch.autograd.grad(b, x, w)[0])

    def test_zero_initial_control_and_decoder_only_gradients(self):
        model = self.build("delta")
        image = torch.rand(2, 1, 128, 128, requires_grad=True)
        field = torch.randn_like(image, requires_grad=True)
        ctx = model.observe(image, field)
        self.assertEqual(ctx[1], 1)
        aligned = model.decode(image, ctx, "aligned")
        off = model.decode(image, ctx, "off")
        torch.testing.assert_close(aligned, off, rtol=0, atol=0)
        aligned.mean().backward()
        self.assertGreater(float(model.project[-1].weight.grad.norm()), 0.)
        self.assertTrue(all((p.grad is not None) == p.requires_grad for p in model.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.backbone.stem.parameters()))
        self.assertTrue(torch.isfinite(image.grad).all())
        self.assertTrue(torch.isfinite(field.grad).all())
        with torch.no_grad():
            model.project[-1].weight.normal_(0, .1)
            changed = model.decode(image, ctx, "aligned")
            self.assertFalse(torch.equal(changed, off))
            torch.testing.assert_close(model.decode(image, ctx, "off"), off, atol=0, rtol=0)
            torch.testing.assert_close(changed, model(image, -field), atol=0, rtol=0)
            self.assertLess(float((changed-image).abs().max()), 8/255+1e-6)

    def test_disabled_projection_cannot_change_output(self):
        for mode in ("continue", "supervise"):
            model = self.build(mode)
            self.assertFalse(any(p.requires_grad for p in model.project.parameters()))
            x = torch.rand(1, 1, 128, 128)
            eps = torch.randn_like(x)
            first = model(x, eps)
            model.project[-1].weight.normal_(0, .5)
            torch.testing.assert_close(model(x, eps), first, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                model(x, eps[..., ::2])
