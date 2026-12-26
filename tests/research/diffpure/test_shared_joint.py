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

    def test_periodic_bundle_restores_non_parameter_state_and_rejects_high_observation(self):
        from advpur.research.diffpure.shared_restore.periodic_single import PeriodicRestore
        m = self.model.requires_grad_(False)
        state = {k: v.clone() for k, v in m.state_dict().items()}
        x = self.x.clone().requires_grad_()
        labels = ["a", "b", "c"]
        net = PeriodicRestore(m, torch.nn.Linear(8, 3), labels).eval().requires_grad_(False)
        self.assertIn("semantic.stem.2", net.periodic_layers)
        self.assertTrue(all(m.get_submodule(k).padding_mode == "circular" for k in net.periodic_layers))
        torch.testing.assert_close(m.state_dict(), state, rtol=0, atol=0)
        out = net.predict(x)
        torch.testing.assert_close(net(x, self.noise), out.image, rtol=0, atol=0)
        shifted = net.predict(x.roll((2, -4), (-2, -1)))
        torch.testing.assert_close(out.image, shifted.image.roll((-2, 4), (-2, -1)), rtol=0, atol=1e-5)
        torch.testing.assert_close(out.logits, shifted.logits, rtol=0, atol=1e-5)
        for v in (out.image, out.logits):
            grad = torch.autograd.grad(v.square().mean(), x, retain_graph=True)[0]
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        for source in ("single", "pair", "none"):
            with self.assertRaises(ValueError):
                net(x, self.noise, source=source)

    def test_single_bundle_uses_one_pass_and_keeps_linear_readout_separate(self):
        from advpur.research.diffpure.shared_restore.single import SingleRestore
        m = self.model.requires_grad_(False)
        labels = ["a", "b", "c"]
        head = torch.nn.Linear(8, 3)
        deploy = SingleRestore(m, head, labels).requires_grad_(False)
        x = self.x.clone().requires_grad_()
        for source, count in (("self", 1), ("single", 2), ("pair", 3)):
            hits, seen = [], []
            h = m.backbone.input_blocks[0].register_forward_hook(lambda *_: hits.append(1))
            callback = head.register_forward_hook(lambda *_: seen.append(1))
            try:
                result = deploy.predict(x, self.noise, source=source)
                self.assertEqual(len(hits), count)
                self.assertEqual(len(seen), 1)
                self.assertEqual(result.logits.shape, (2, 3))
                self.assertEqual(result.descriptor.shape, (2, 8))
                torch.testing.assert_close(result.image, deploy(x, self.noise, source=source), rtol=0, atol=0)
                self.assertEqual(len(seen), 1)
            finally:
                h.remove()
                callback.remove()
            ref = IntegratedRestore(m, source="self" if source == "self" else "early", paired=source != "single")
            torch.testing.assert_close(ref(x, self.noise), result.image, rtol=0, atol=0)
            for value in (result.image, result.logits):
                grad = torch.autograd.grad(value.square().mean(), x, retain_graph=True)[0]
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        base = deploy.predict(x)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.fill_(1)
        changed = deploy.predict(x)
        torch.testing.assert_close(base.image, changed.image, atol=0, rtol=0)
        self.assertFalse(torch.equal(base.logits, changed.logits))
        with self.assertRaises(ValueError):
            deploy(x.double())
        with self.assertRaises(ValueError):
            deploy(x, source="none")
        with self.assertRaises(ValueError):
            deploy(x, self.noise[:1], source="pair")
        with self.assertRaises(ValueError):
            SingleRestore(m, head, ["a", "a", "c"])
        with self.assertRaises(ValueError):
            SingleRestore(m, head, labels, source="off")
        high = SingleRestore(m, head, labels, source="pair")
        torch.testing.assert_close(high(x, self.noise), deploy(x, self.noise, source="pair"), rtol=0, atol=0)
        torch.testing.assert_close(high.predict(x, self.noise).descriptor,
                                   deploy.predict(x, self.noise, source="pair").descriptor, rtol=0, atol=0)
