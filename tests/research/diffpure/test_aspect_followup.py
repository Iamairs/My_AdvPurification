"""Controls that separate feature choice, actual angle labels and paired statistics."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT/"scripts/research/diffpure/aspect_discrimination"
with patch.object(sys,"path",[str(ROOT/"src"),str(SCRIPT),*sys.path]):
    from advpur.research.diffpure.aspect_discrimination import prototypes as p
    from summarize_adaptive import matched, verify_batch
    from summarize_extra import summarize_seeds


def rows():
    return [dict(sample=str(i),split="train",az=a,label=i//6)
            for i,a in enumerate([350,1,100,120,220,250]*2)]


class TestPrototype(unittest.TestCase):
    def test_circular_sector_and_shuffle(self):
        angles = torch.tensor([359.,0.,7.49,7.5,352.5,360.,-10.])
        self.assertEqual(p.sectors(angles,24).tolist(),[0,0,0,1,0,0,23])
        records = rows()
        h = torch.eye(12)
        original = p.build_bank(h,records,"angle",3,classes=2)
        shuffled = p.build_bank(h,records,"shuffle",3,seed=81,classes=2)
        torch.testing.assert_close(original[1],shuffled[1])
        self.assertFalse(torch.equal(original[2],shuffled[2]))
        duplicate = p.build_bank(h,records,"shuffle",3,seed=81,classes=2)
        torch.testing.assert_close(shuffled[2],duplicate[2])
        self.assertEqual(original[1].tolist(),[[2,2,2],[2,2,2]])
        self.assertTrue(torch.equal(original[0][0,:,6:],torch.zeros(3,6)))

    def test_invalid_training_population(self):
        h = torch.eye(12)
        for case in ("holdout","duplicate","empty","missing"):
            records = rows()
            bins = 3
            if case=="holdout":
                records[0]["split"] = "test"
            elif case=="duplicate":
                records[0]["sample"] = "9"
            elif case=="missing":
                records[0]["az"] = float("nan")
            else:
                bins = 20
            with self.assertRaises(ValueError):
                p.build_bank(h,records,"angle",bins,classes=2)

    def test_appearance_has_no_angle_input(self):
        records = rows()
        h = torch.eye(6).repeat(2,1)
        a = p.build_bank(h,records,"cluster",3,seed=141,classes=2)
        for r in records:
            r["az"] = 0.
        b = p.build_bank(h,records,"cluster",3,seed=141,classes=2)
        torch.testing.assert_close(a[0],b[0])
        self.assertEqual(a[1].sum().item(),len(h))
        self.assertTrue((a[1]>0).all())

    def test_gallery_mass_and_gradient(self):
        records = rows()[:7]
        h = torch.tensor([[1.,0.]]*6+[[0.,1.]])
        v,c,_ = p.build_bank(h,records,"gallery",1,classes=2)
        x = torch.tensor([[.3,.3],[-.1,-.2]],requires_grad=True)
        output = p.logits(x,v,c,.1)
        self.assertAlmostEqual(float(output[0,0].detach()),float(output[0,1].detach()),places=5)
        torch.testing.assert_close(output,p.logits(x,v,c,.1,"max"))
        self.assertTrue((output[1]<0).all())
        grad, = torch.autograd.grad(output[:,0].sum(),x)
        self.assertTrue(torch.isfinite(grad).all() and (grad.norm(dim=1)>0).all())


class TestAnalysis(unittest.TestCase):
    def test_seeds_do_not_multiply_the_denominator(self):
        a = [[1,1,0,0],[1,0,1,0]]
        b = [[0,0,0,0],[0,0,0,1]]
        v = summarize_seeds(a,b)
        self.assertEqual((v["n"],v["seeds"]),(4,2))
        self.assertAlmostEqual(v["delta_pp"],37.5)
        self.assertEqual(v["saved"],2.)
        self.assertEqual(v["harmed"],.5)
        with self.assertRaises(ValueError):
            summarize_seeds(a,b[:1])

    def test_mcnemar(self):
        self.assertEqual(matched([1,0],[1,0])["exact_p"],1.)
        self.assertAlmostEqual(matched([1]*5,[0]*5)["exact_p"],.0625)
        self.assertEqual(matched([1,1,0,0],[0,1,0,1])["delta_pp"],0.)

    def test_budget_and_sample_alignment(self):
        x,y = torch.zeros(2,1,4,4),torch.tensor([0,1])
        ids = ["a","b"]
        rec = dict(adv=x.clone(),ids=ids,y=y,linf=torch.zeros(2),grad=torch.ones(2),
                   pred={r:y for r in ("clean","pgd","aa","adaptive")})
        verify_batch(rec,x,y,ids,8/255)
        for bad in (dict(ids=ids[::-1]),dict(grad=torch.zeros(2)),dict(adv=x+.1),
                    dict(adv=x+.1,linf=torch.tensor([.1,.1])),dict(adv=x-1.),dict(pred={"clean":y})):
            with self.assertRaises(ValueError):
                verify_batch({**rec,**bad},x,y,ids,8/255)
