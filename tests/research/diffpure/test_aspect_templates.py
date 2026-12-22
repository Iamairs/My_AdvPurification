"""Cross-check template scores, strict margins, and integer witnesses on tiny images."""
import itertools
import unittest

import numpy as np
import torch

from advpur.research.diffpure.aspect_discrimination import templates as t,box_verify as box


class TestIntegerTemplates(unittest.TestCase):
    def setUp(self):
        self.w = torch.tensor([[[5000,-4000,-600, -400],[-400, -400,400,400]],
                               [[3000, -800,-1700,-500],[0,400,0,-400]],
                               [[-100,100,0,0],[600,0,-600,0]]],dtype=torch.int32)
        self.x = torch.tensor([[99,80,91,92],[14,99,20,35],[225,58,89,222],[100,100,100,100]])
        self.y = torch.tensor([0,1,2,1])

    def test_zero_mean_rounding_and_forward(self):
        v = torch.rand(6,16)
        v = t.shrink(v,.25)
        q = t.quantize(v)
        self.assertTrue((q.sum(1)==0).all())
        self.assertLessEqual(float((q.double()-v.double()*t.SCALE).abs().max()),1.01)
        net = t.TemplateClassifier(self.w)
        x = self.x.view(-1,1,2,2).double()/255
        torch.testing.assert_close(net(x),net(x+.001),rtol=0,atol=1e-12)
        with self.assertRaises(ValueError):
            t.to_pixels(x+.0001,2)
        with self.assertRaises(ValueError):
            t.TemplateClassifier(self.w+1)

    def test_direct_integer_check_and_exhaustive_vertices(self):
        score,margins,single = t.integer_margins(self.x,self.y,self.w,(0,8,16))
        net = t.TemplateClassifier(self.w)
        x = self.x.view(-1,1,2,2).double()/255
        torch.testing.assert_close(net(x),score.double()/(255*t.SCALE))
        self.assertTrue((margins[8]>=single[8]).all())
        self.assertTrue((margins[8]<=margins[0]).all() and (margins[16]<=margins[8]).all())
        self.assertFalse(t.certified(margins[0])[-1])
        self.assertTrue(t.certified(margins[8]).any())
        for i,(a,label) in enumerate(zip(self.x,self.y)):
            vertices = a+8*torch.tensor(list(itertools.product((-1,1),repeat=4)))
            scores = (vertices @ self.w.long().flatten(0,1).T).view(-1,3,2)
            good = scores[:,label]
            bad = scores[:,torch.arange(3)!=label].flatten(1)
            brute = (good[:,:,None]-bad[:,None,:]).amin(0).amax(0).amin()
            self.assertEqual(int(brute),int(margins[8][i]))
            true_min = (good.amax(1)-bad.amax(1)).amin()
            self.assertGreaterEqual(true_min,brute)

    def test_fusion_bounded_and_differentiable(self):
        head = t.TemplateClassifier(self.w)
        aux = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,3)).double()
        model = t.BoundedFusion(head,aux,.1)
        x = (self.x.view(-1,1,2,2).double()/255).requires_grad_(True)
        out = model(x)
        extra = out-head(x)
        self.assertTrue((extra>=0).all() and (extra<=.1).all())
        torch.testing.assert_close(extra.sum(1),torch.full((4,),.1,dtype=torch.double))
        grad = torch.autograd.grad(out[:,1].sum(),x)[0]
        self.assertTrue(torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=1)>0).all())
        self.assertFalse(t.certified(torch.tensor([0]))[0])
        self.assertFalse(t.certified(torch.tensor([int(t.SCALE*255*.1)]),.1)[0])
        self.assertTrue(t.certified(torch.tensor([int(t.SCALE*255*.101)]),.1)[0])

    def test_counterexample_to_single_witness_necessity(self):
        w = torch.tensor([[[1,-1,0,0],[0,0,1,-1]],
                          [[1,-1,-1,1],[-1,1,1,-1]]],dtype=torch.int32)*1000
        raw = torch.tensor([[120,100,120,100]])
        _,m,s = t.integer_margins(raw,torch.tensor([0]),w,(8,))
        self.assertGreater(int(m[8]),0)
        self.assertLessEqual(int(s[8]),0)
        self.assertTrue(t.certified(m[8])[0])

    def test_independent_integer_products(self):
        scores,margins,_ = t.integer_margins(self.x,self.y,self.w)
        s,d = box.integer_scores(self.x.numpy(),self.w.long().numpy())
        np.testing.assert_array_equal(scores.numpy(),s.reshape(4,3,2).max(2))
        for i,y in enumerate(self.y.tolist()):
            m,rivals = box.pair_rows(s[i:i+1],d,y,2,8)
            self.assertEqual(int(m.min()),int(margins[8][i]))
            self.assertTrue((rivals//2!=y).all())

    def test_mixed_witness_and_shared_counterexample(self):
        lo = np.array([0,1],dtype=np.int64)
        hi = np.array([10,1],dtype=np.int64)
        # max(x-4,6-x) >= 1, although each component goes negative individually.
        a = np.array([[1,-4],[-1,6]],dtype=np.int64)
        status,iterations,proof = box.solve_rival(a,lo,hi,0)
        self.assertEqual(status,"robust")
        self.assertGreater(iterations,0)
        self.assertEqual(proof.sum(),box.MIX)
        # A shared counterexample is in the interior, neither box vertex works.
        b = np.array([[1,-6],[-1,4]],dtype=np.int64)
        status,iterations,proof = box.solve_rival(b,lo,hi,0)
        self.assertEqual(status,"error")
        self.assertTrue((b @ proof<0).all())
        self.assertTrue((proof>=lo*box.MIX).all() and (proof<=hi*box.MIX).all())
        self.assertEqual(box.solve_rival(b,lo,hi,2)[0],"open")
