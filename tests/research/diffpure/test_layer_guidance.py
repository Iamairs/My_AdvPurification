"""Tests for observable margins and differentiating through feature guidance."""
import unittest
from unittest.mock import patch

import torch

from advpur.research.diffpure import layer_guidance as lg
from advpur.research.diffpure.aspect_discrimination.templates import TemplateClassifier


class TestLayerGuidance(unittest.TestCase):
    def test_margin_certifies_only_template_decision(self):
        weights = torch.tensor([[[32768,-32768,0,0]],[[0,0,32768,-32768]]],dtype=torch.int32)
        bank = TemplateClassifier(weights)
        refs = lg.References(None,{},bank,torch.eye(2))
        x = torch.tensor([[[[.8,.2],[.4,.4]]],[[[.51,.49],[.5,.5]]]])
        target, bound, values = refs.template(x)
        torch.testing.assert_close(values,bank(x))
        self.assertAlmostEqual(bound[0].item(), .6-4*8/255, places=6)
        self.assertLess(float(bound[1]),0)
        self.assertEqual(refs(x,"gated")[1].tolist(),[1.,0.])
        offsets = torch.cartesian_prod(*[torch.tensor([-8,8])]*4).view(-1,1,2,2)/255
        self.assertTrue((bank(x[:1]+offsets).argmax(1)==0).all())
        self.assertTrue((bank(x[1:]+offsets).argmax(1)==1).any())
        self.assertEqual(target.argmax(1).tolist(),[0,0])

    @staticmethod
    def encode(_, x):
        a,b = x.flatten(1).unbind(1)
        return [torch.stack((a**2, a*b, b.sin()),1)],None

    @patch.object(lg,"encode",new=encode.__func__)
    def test_outer_gradient_matches_finite_differences(self):
        z = torch.tensor([[[[.2,.7]]]],dtype=torch.double,requires_grad=True)
        t = torch.tensor([[.8,.25,.3]],dtype=torch.double,requires_grad=True)
        fn = lambda x,y: lg.refine(None,x,y,x.new_ones(len(x)))
        self.assertTrue(torch.autograd.gradcheck(fn,(z,t)))
        x = fn(z,t)
        self.assertLessEqual(float((x-z).abs().max().detach()),6/255)
        with torch.no_grad():
            torch.testing.assert_close(x,fn(z,t))
            torch.testing.assert_close(lg.refine(None,z,t,z.new_zeros(1)),z)

    def test_inside_only_last_four(self):
        class Pur:
            noise_steps,steps,sampler = 180,20,"ddim"

            def __init__(self):
                self.process = self

            def q_sample(self, x, t, noise):
                return x

            def _reverse(self, x, denoised_fn):
                for _ in range(20):
                    x = denoised_fn(x)
                return x

        class Refs:
            base = torch.nn.Identity()

            def __call__(self,x,kind):
                return x,x.new_ones(len(x))

        with patch.object(lg,"steer",side_effect=lambda base,z,*args:z) as step:
            v = torch.rand(3,1,2,2)
            torch.testing.assert_close(lg.Guided(Pur(),Refs(),"template",True)(v),v)
            self.assertEqual(step.call_count,4)
