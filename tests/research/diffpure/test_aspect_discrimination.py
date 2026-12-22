"""Safety of angular supervision, response gradients and no-op initialization."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
with patch.object(sys, "path", [str(ROOT/"src"), *sys.path]):
    from advpur.research.diffpure.aspect_discrimination import geometry, objectives, chain, features


class DummyProcess:
    alphas_cumprod = [.7]*1000

    def q_sample(self, x, t, noise):
        return x*.8 + .1*noise


class DummyPurifier:
    process = DummyProcess()
    noise_steps = 180
    sampler = "ddim"
    steps = 20

    def _reverse(self,x):
        return x*.98

    def noise_model(self,state,t):
        return state.square()*.1


class TestAspect(unittest.TestCase):
    def test_boundary_and_no_invalid_positive(self):
        records = [
            dict(sample=str(i), split="train", label=c, serial=s, scene=q,
                 depression=d, az=az)
            for i,(c,s,q,d,az) in enumerate([
                (0,"x","one",17,359), (0,"x","two",17,1),
                (0,"x","three",17,140), (1,"y","four",17,2),
                (0,"y","five",17,1), (0,"x","one",17,1),
                (0,"x","six",15,0)])]
        groups = geometry.neighbors(records)
        self.assertEqual(groups["near"][0].tolist(), [1])
        self.assertEqual(groups["same"][0].tolist(), [1,2])
        self.assertEqual(groups["aligned"][0].tolist(), [3])
        rec = geometry.pair_choices(groups,np.eye(len(records)),2,841)
        self.assertTrue(rec["valid"][0])
        self.assertFalse(rec["valid"][2])
        self.assertTrue(np.all(rec["near"][:,0]==1))
        records[-1]["split"] = "val"
        with self.assertRaises(ValueError):
            geometry.neighbors(records)

    def test_antithetic_response_and_gradient(self):
        pur = DummyPurifier()
        x = torch.rand(2,1,32,32,requires_grad=True)
        probe = torch.randn_like(x)
        q = chain.last_response(pur,x,probe)
        torch.testing.assert_close(q,chain.last_response(pur,x,-probe))
        out = chain.subtract(x,q)
        self.assertTrue(((out>=0)&(out<=1)).all())
        a,b = torch.autograd.grad(out.square().mean(),(x,q))
        self.assertTrue(torch.isfinite(a).all() and a.norm()>0 and b.norm()>0)

    def test_image_only_identity_and_bound(self):
        model = objectives.ImageAdapter()
        z = torch.rand(3,1,32,32,requires_grad=True)
        edited = model(z)
        torch.testing.assert_close(z,edited,atol=0,rtol=0)
        edited.sum().backward()
        torch.testing.assert_close(z.grad,torch.ones_like(z))
        with torch.no_grad():
            model.layers[-1].weight.fill_(1.)
            model.layers[-1].bias.fill_(20.)
            output = model(z)
            self.assertLessEqual((output-z).abs().max(),8/255+1e-6)
            self.assertTrue(((output>=0)&(output<=1)).all())

    def test_margin_and_prototypes(self):
        x = torch.tensor([[1.,0.],[2.,0.],[0.,3.]])
        y = torch.tensor([0,0,1])
        torch.testing.assert_close(features.class_prototypes(x,y,2),torch.eye(2))
        torch.testing.assert_close(features.margin(x,y),torch.tensor([1.,2.,3.]))

    def test_feature_supervision_sign_and_mask(self):
        x = torch.eye(2)
        same,pos,disc = objectives.feature_losses(x,x,x,x.flip(0),torch.ones(2,dtype=torch.bool))
        self.assertEqual(float(same+pos+disc),0.)
        _,pos,disc = objectives.feature_losses(x,x,x.flip(0),x,torch.tensor([False,True]))
        self.assertGreater(float(disc),1.)
        self.assertEqual(float(pos),1.)
        _,pos,disc = objectives.feature_losses(x,x,x.flip(0),x,torch.tensor([False,False]))
        self.assertEqual(float(pos+disc),0.)

    def test_supervised_contrastive(self):
        x=torch.eye(4).repeat(2,1)
        y=torch.arange(4).repeat(2)
        self.assertLess(objectives.supervised_contrastive(x,y),
                        objectives.supervised_contrastive(x,torch.arange(4).repeat_interleave(2)))
