"""Cross-check template scores, strict margins, and integer witnesses on tiny images."""
import itertools
import unittest

import numpy as np
import torch

from advpur.research.diffpure.aspect_discrimination import templates as t,box_verify as box
from advpur.research.diffpure.aspect_discrimination import offsets,group_controls,reference,margin_fit,window_verify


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

    def test_balanced_and_size_matched(self):
        x = torch.eye(9,dtype=torch.double)
        target = torch.tensor([2,3,4])
        for mode in ("balanced","matched"):
            idx = group_controls.partition(x,3,mode,29,starts=2,target=target)
            self.assertEqual(torch.bincount(idx).tolist(),[3,3,3] if mode=="balanced" else [2,3,4])

    def test_all_translations_share_the_same_coordinates(self):
        v = torch.arange(36,dtype=torch.long).reshape(1,1,6,6)*3
        y = torch.tensor([0])
        dist = offsets.integer_distances(self.w,1)
        h,m = offsets.evaluate_lattice(v,y,self.w,1,1,dist)
        model = offsets.WindowClassifier(self.w,1)
        for j,(r,c) in enumerate(offsets.lattice(1)):
            chip = torch.roll(v,(-r,-c),(-2,-1))
            expanded = []
            for dy,dx in offsets.lattice(1):
                kernel = torch.zeros(3,2,6,6,dtype=torch.long)
                kernel[:,:,2+dy:4+dy,2+dx:4+dx] = self.w.view(3,2,2,2)
                expanded.append(kernel.flatten(2))
            bank = torch.cat(expanded,dim=1)
            score = bank @ chip.flatten()
            win = bank[0,score[0].argmax()]
            others = bank[1:].flatten(0,1)
            lower = (win-others) @ chip.flatten()-8*(win-others).abs().sum(1)
            self.assertEqual(int(m[0,j]),int(lower.min()))
            pred = model(chip.double()/255).argmax(1)
            self.assertEqual(bool(h[0,j]),bool(pred==y))

    def test_soft_reference_without_query_labels(self):
        x = torch.linspace(.3,.5,48).view(12,1,2,2)
        y = torch.arange(3).repeat_interleave(4)
        membership = torch.tensor([0,1,0,1]*3)
        images = reference.mean_images(x,y,membership,2,classes=3)
        torch.testing.assert_close(images[0],(x[0]+x[2])/2)
        net = reference.Restore(self.w,images)
        z = torch.full_like(x,.4,requires_grad=True)
        x = x.requires_grad_(True)
        out = net(x,z)
        self.assertLessEqual(float((out-z).detach().abs().max()),8/255+1e-6)
        grads = torch.autograd.grad(out.sum(),(x,z))
        for g in grads:
            self.assertTrue(torch.isfinite(g).all() and g.norm()>0)
        alt = reference.Restore(self.w,images,observed=True)
        torch.testing.assert_close(alt.retrieve(x),x)
        self.assertFalse(torch.allclose(out,alt(x,z)))

    def test_assigned_margin_sign_and_group(self):
        x = self.x.double()/255
        w = (self.w.flatten(0,1).double()/t.SCALE).requires_grad_(True)
        idx = self.y*2
        m = margin_fit.assigned_margin(x,w,self.y,idx,2,8/255)
        vertices = torch.tensor(list(itertools.product((-1,1),repeat=4))).double()*(8/255)
        for i,v in enumerate(x):
            all_scores = (v+vertices) @ w.T
            own = all_scores[:,idx[i]]
            alt = all_scores[:,torch.arange(len(w))//2!=self.y[i]].amax(1)
            torch.testing.assert_close(m[i],(own-alt).amin())
        with self.assertRaises(ValueError):
            margin_fit.assigned_margin(x,w,self.y,idx.roll(1),2,8/255)
        m.sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all() and w.grad.norm()>0)

    def test_exact_bank_embedding_and_zero_budget(self):
        w,labels,d = window_verify.expand(self.w,1)
        actual = np.abs(w[:,None]-w[None,:]).sum(-1)
        np.testing.assert_array_equal(d,actual)
        a = np.arange(16,dtype=np.int64)**2
        score = w @ a
        expected = np.array([score[labels==i].max() for i in range(3)])
        net = offsets.WindowClassifier(self.w,1)
        original = torch.from_numpy(a).double().view(1,1,4,4)/255
        np.testing.assert_allclose(net(original).numpy()[0],expected/(255*t.SCALE))
        for y in range(3):
            status,*_ = window_verify.verify(a,y,score,w,labels,d,0,0)
            self.assertEqual(status,"robust" if y==expected.argmax() else "clean_error")

    def test_column_generation(self):
        a = np.array([[1,-4],[-1,6]],dtype=np.int64)
        z = np.zeros(2,dtype=np.int64)
        lo,hi = np.array([0,1],dtype=np.int64),np.array([10,1],dtype=np.int64)
        status,_,size = window_verify.close_pair(a,z,0,lo,hi,0)
        self.assertEqual((status,size),("robust",2))
        status,_,size = window_verify.close_pair(a,z,0,lo,hi,0,limit=1)
        self.assertEqual(status,"open")

    def test_near_tie_recheck(self):
        from advpur.research.diffpure.aspect_discrimination import window_boundary as wb
        x = np.array([0,1,99,255],dtype=np.float32)/255
        wide,shared = wb.bounds(x)
        for center in (np.array([0,1,99,255]),x.astype(np.float64)*255):
            self.assertTrue(np.all(wide[0]/wb.Q<=np.maximum(center-8,0)))
            self.assertTrue(np.all(wide[1]/wb.Q>=np.minimum(center+8,255)))
            self.assertTrue(np.all(shared[0]/wb.Q>=np.maximum(center-8,0)))
            self.assertTrue(np.all(shared[1]/wb.Q<=np.minimum(center+8,255)))
        rival = np.zeros(2,dtype=np.int64)
        interval = (np.array([0,1],dtype=np.int64)*wb.Q,np.array([10,1],dtype=np.int64)*wb.Q)
        for delta,outcome in ((1,"robust"),(0,"open"),(-1,"error")):
            own = np.array([[1,-5+delta],[-1,5+delta]],dtype=np.int64)
            status,gap,_ = wb.refine(own,rival,interval,interval,0)
            self.assertEqual(status,outcome)
            if delta:
                self.assertEqual(gap,delta/(255*t.SCALE))

    def test_probability_envelope(self):
        from advpur.research.diffpure.aspect_discrimination import fusion_bounds as fb
        x = np.array([125,100],dtype=np.int64)
        own = np.array([[t.SCALE,-t.SCALE]],dtype=np.int64)
        rivals = np.array([[0,0]],dtype=np.int64)
        for bias in (25,45,-45):
            x[0] = x[1]+bias
            lower = np.array([(bias-16)*t.SCALE],dtype=np.int64)
            for sign in (-1,1):
                status,point,index = fb.compare(x,own,rivals,lower,sign)
                if (bias-16)/255+sign*.1>0:
                    self.assertEqual(status,"robust")
                    self.assertIsNone(point)
                else:
                    self.assertEqual((status,index),("error",0))
                    self.assertTrue((np.abs(point/box.MIX-x)<=8).all())
                    self.assertLess(float((own @ point)[0])/(box.MIX*t.SCALE*255)+sign*.1,0)
