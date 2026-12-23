"""Counterfactual controls, reliability features and outer-gradient checks."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from advpur.research.diffpure import guidance_response as gr
from advpur.research.diffpure.aspect_discrimination.templates import TemplateClassifier

HERE = Path(__file__).resolve().parents[3] / "scripts/research/diffpure/layer_guidance"
with patch.object(sys, "path", [str(HERE), *sys.path]):
    from v3_paths import separate
    from v3_learn import events, fuse
    from v3_cohort import pick
    from v3_evidence import simultaneous
    from v3_queue import JOBS
    from v3_chain import config
from advpur.research.diffpure.response_pipeline import Pipeline


class TestResponse(unittest.TestCase):
    def test_confirm_protocol_and_confidence_intervals(self):
        config_main = config("confirm",8,"ce","learned")
        self.assertEqual([config_main[k] for k in ("steps","eot","restarts")],[40,4,2])
        self.assertEqual(config("confirm",8,"ce","bank")["eot"],1)
        self.assertEqual(len(set(k for k,_,_ in JOBS)),len(JOBS))
        lo,hi = simultaneous(0,0,100,6)
        self.assertLess(lo,0)
        self.assertGreater(hi,0)
        self.assertGreater(simultaneous(200,2,500,6)[0],0)

    def test_controller_replay_with_and_without_grad(self):
        class Fake(torch.nn.Module):
            def base(self,x):
                return x.flatten(1)

            def direction(self,x,z):
                return z + x.square()*.005

            def observe(self,x,z,out):
                return torch.cat([x.flatten(1),z.flatten(1)],1),z.flatten(1),x.flatten(1)

        model = Pipeline(Fake(),None,gr.Controller(4,0),{}, "learned")
        x = torch.tensor([[[[.25,.4]]]],requires_grad=True)
        y = model.outputs(x,x.sin(),["learned","fusion"])
        ref = torch.autograd.grad(y["learned"].sum(),x)[0]
        self.assertTrue(torch.isfinite(ref).all())
        with torch.no_grad():
            trial = model.outputs(x,x.sin(),["learned","fusion"])
            for name in trial:
                torch.testing.assert_close(y[name],trial[name])

    def test_stratified_sampling(self):
        import random
        rows = [dict(sample=(c,j),label=c,az=j*30,serial=str(j%2)) for c in range(10) for j in range(12)]
        ids = pick(rows,7,random.Random(1))
        self.assertEqual(len(set(ids)),70)
        for k in range(10):
            self.assertEqual(sum(c==k for c,j in ids),7)

    def test_observed_event_labels(self):
        x = torch.eye(2).repeat(2,1)
        p = dict(label=torch.zeros(4,dtype=torch.long),logits=x,proposal=x[[1,0,0,1]])
        self.assertEqual(events(p).tolist(),[2,1,0,0])
        torch.testing.assert_close(fuse(x,x.flip(1),torch.ones(4),.15),(x/.15).softmax(1))

    def test_matched_clipped_energy(self):
        z = torch.tensor([[[[0., .9, .4, 1.]]]])
        d = torch.tensor([[[[-.2, .3, -.5, .2]]]])
        out = gr.match_energy(z,d,torch.tensor([.08]))
        torch.testing.assert_close(gr.rms(out-z),torch.tensor([.08]),atol=2e-6,rtol=0)
        self.assertTrue(((out>=0)&(out<=1)).all())

    def test_gradient_path_decomposition(self):
        x = torch.tensor([[[[.25,.4]]],[[[.2,.3]]]],requires_grad=True)
        z = x.sin()
        pred = z + x.square()
        metrics = separate(x,z,pred,x.flatten(1).mean(1),torch.nn.Flatten(),torch.tensor([0,1]))
        self.assertLess(float(metrics["reconstruction"].max()),1e-5)
        for k in ("z","w","d"):
            self.assertTrue((metrics[k]>0).all())

    def test_direction_observables_and_controller(self):
        def encode(_,x):
            a,b,c,d = x.flatten(1).unbind(1)
            return [torch.stack([a*b,c+d],1)], torch.stack([b*c,d.sin()],1)

        x = torch.tensor([[[[.6,.5],[.4,.33]]]],requires_grad=True)
        w = torch.tensor([[[32768,-32768,0,0]],[[0,0,32768,-32768]]],dtype=torch.int32)
        m = gr.Response(None,TemplateClassifier(w),torch.eye(2),torch.eye(2).unsqueeze(1))
        h = gr.Controller(10,0)
        with torch.no_grad():
            h.predict.weight.fill_(.01)
            h.predict.weight[1,8] = .2
            h.predict.bias.zero_()
        def f(v):
            z = v*.7
            a = m.direction(v,z,"feature")
            feat,_,_ = m.observe(v,z,a)
            return gr.blend(z,a,h.gain(feat))
        with patch.object(gr,"encode",new=encode):
            y = f(x)
            grad = torch.autograd.grad(y.sum(),x)[0]
            with torch.no_grad():
                torch.testing.assert_close(y,f(x))
                dx = torch.zeros_like(x)
                dx[0,0,0,0] = .0002
                fd = (f(x+dx)-f(x-dx)).sum()/.0004
                torch.testing.assert_close(grad[0,0,0,0],fd,atol=.002,rtol=.002)
