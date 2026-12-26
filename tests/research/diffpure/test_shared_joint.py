import unittest

import torch

from advpur.common.models.diffusion import build_diffusion
from advpur.research.diffpure.shared_restore.joint import JointDenoiser, angular_error
from advpur.research.diffpure.shared_restore.refinement import IntegratedRestore


class TestJointRestore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        backbone, diffusion = build_diffusion(dict(
            image_size=16, in_channels=1, model_channels=32, attention_resolutions=[8],
            channel_mult=[1, 2], num_res_blocks=1, learn_sigma=True, diffusion_steps=1000,
            noise_schedule="linear", use_scale_shift_norm=True, resblock_updown=False))
        # Upstream initial residuals are zero. Exercise both outputs and the time condition.
        with torch.no_grad():
            for p in backbone.parameters():
                if p.ndim > 1 and p.abs().max().item() == 0:
                    p.normal_(0, .011)
        self.model = JointDenoiser(backbone, diffusion, torch.zeros(8), torch.tensor(.7)).eval()
        self.x = .18+.64*torch.rand(2, 1, 16, 16)
        self.noise = torch.randn_like(self.x)

    def test_direct_epsilon_pass_and_parameter_sharing(self):
        m = self.model
        state, time = m.state(self.x, 16)
        expected = m.backbone(state, time)
        output = m.decode(*m.encode(state, time))
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        enc, dec = [], []
        a = m.backbone.input_blocks[0].register_forward_hook(lambda *_: enc.append(1))
        b = m.backbone.output_blocks[-1].register_forward_hook(lambda *_: dec.append(1))
        try:
            restored = m(self.x, self.noise)
            self.assertEqual((len(enc), len(dec)), (3, 1))
            self.assertEqual(restored.shape, self.x.shape)
            self.assertLess(float((restored-self.x).detach().abs().max()), 8/255+1e-6)
            torch.testing.assert_close(restored, m(self.x, -self.noise), rtol=0, atol=0)
            enc.clear()
            dec.clear()
            _ = m(self.x, self.noise, source="self")
            self.assertEqual((len(enc), len(dec)), (1, 1))
        finally:
            a.remove()
            b.remove()

    def test_semantics_and_image_have_gradients_through_the_same_network(self):
        m = self.model
        hint = m.observe(self.x, self.noise)
        image, low = m.estimate(self.x, hint)
        first = m.backbone.input_blocks[0][0].weight
        loss = angular_error(hint, torch.rand_like(low))
        semantic = torch.autograd.grad(loss, first, retain_graph=True)[0]
        visual, upstream = torch.autograd.grad(image.square().sum(), (first, hint))
        for grad in (semantic, visual, upstream):
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

    def test_bounded_adjustment_and_fixed_or_updated_reference(self):
        x = self.x.clone().requires_grad_()
        m = self.model.eval().requires_grad_(False)
        default = IntegratedRestore(m)
        torch.testing.assert_close(default(x, self.noise), m(x, self.noise), rtol=0, atol=0)
        for refresh, calls in ((False, 5), (True, 9)):
            restore = IntegratedRestore(m, gain=3., detail=2., protect=1., steps=3, refresh=refresh)
            seen = []
            hook = m.backbone.input_blocks[0].register_forward_hook(lambda *_: seen.append(1))
            try:
                z = restore(x, self.noise)
                self.assertEqual(len(seen), calls)
                self.assertLess(float((z-x).abs().max().detach()), 8/255+2e-6)
                grad = torch.autograd.grad(z.square().sum(), x)[0]
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            finally:
                hook.remove()

    def test_differentiable_input_and_no_hint_leak_when_disabled(self):
        m = self.model.requires_grad_(False)
        x = self.x.clone().requires_grad_()
        direction = torch.randn_like(x)
        direction /= direction.norm()
        score = torch.randn_like(x)
        gradient = torch.autograd.grad((m(x, self.noise)*score).sum(), x)[0]
        h = .01
        with torch.no_grad():
            diff = (m(x+h*direction, self.noise)-m(x-h*direction, self.noise))/(2*h)
        torch.testing.assert_close((gradient*direction).sum(), (diff*score).sum(), atol=.001, rtol=.003)
        m.feedback = False
        torch.testing.assert_close(m(x, self.noise), m(x, self.noise*2), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            m(x, self.noise, source="future")
        with self.assertRaises(ValueError):
            m.observe(x, self.noise[:1])
