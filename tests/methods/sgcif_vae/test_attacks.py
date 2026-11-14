from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from advpur.methods.sgcif_vae.attacks import FixedCompanions, fixed_cohort_logits, fixed_cohort_autoattack, joint_pgd


class CoupledClassifier(nn.Module):
    def forward(self, x):
        value = x.flatten(1).mean(1)
        # Depend on companions; AA must not silently shrink the cohort.
        z = value - value.mean()*.1 - .45
        return torch.stack([20*z, -20*z, torch.full_like(z, -5)], 1)


class AttackTests(unittest.TestCase):
    def test_nonfinite_unused_logit_cannot_pass_joint_attack_or_cohort_view(self):
        class Invalid(nn.Module):
            def forward(self, x):
                z=x.flatten(1).mean(1)
                return torch.stack([z,torch.full_like(z,-torch.inf),-z],1)
        x=torch.full((2,1,4,4),.5)
        y=torch.tensor([0,0])
        cfg=dict(epsilon=.1,step_size=.01,steps=0,eot=1,restarts=1,norm='linf',loss='ce')
        with self.assertRaisesRegex(FloatingPointError,'logits'):
            joint_pgd(Invalid(),x,y,cfg)
        with self.assertRaisesRegex(FloatingPointError,'logits'):
            FixedCompanions(Invalid(),x,0)(x[:1])

    def test_fixed_companion_forward_gradient_and_candidate_batching(self):
        net = CoupledClassifier()
        x = torch.tensor([.2,.51,.8])[:,None,None,None].expand(-1,1,4,4).clone()
        leaf = x[1:2].clone().requires_grad_()
        view = FixedCompanions(net, x, 1)
        direct = net(torch.cat([x[:1], leaf, x[2:]]))[1:2]
        torch.testing.assert_close(view(leaf), direct)
        grad = torch.autograd.grad(view(leaf).sum(), leaf)[0]
        expected = torch.autograd.grad(direct.sum(), leaf)[0]
        torch.testing.assert_close(grad, expected)
        candidates = torch.cat([leaf, leaf+.02])
        torch.testing.assert_close(view(candidates), torch.cat([view(candidates[:1]), view(candidates[1:])]))

    def test_joint_pgd_budget_and_coherent_selection(self):
        net = CoupledClassifier()
        x = torch.full((3,1,4,4), .51)
        labels = net(x).argmax(1)
        cfg = dict(epsilon=.1, step_size=.02, steps=5, eot=1, restarts=2, norm='linf', loss='ce')
        adv = joint_pgd(net, x, labels, cfg)
        self.assertLessEqual(float((adv-x).abs().max()), .100001)
        self.assertGreater(int(net(adv).argmax(1).ne(labels).sum()), 0)

    def test_official_aa_fixed_companions_and_re_evaluation(self):
        net = CoupledClassifier()
        x = torch.tensor([.51,.52])[:,None,None,None].expand(-1,1,4,4).clone()
        labels = net(x).argmax(1)
        cfg = dict(norm='linf', epsilon=.1, version='rand', iterations=4, eot=2, restarts=1)
        with tempfile.TemporaryDirectory() as temp:
            adv, info = fixed_cohort_autoattack(net, x, labels, cfg, profile='smoke', seed=3, log_path=Path(temp)/'aa.log')
        self.assertEqual(info['batch_semantics'], 'individual_fixed_clean_companions')
        self.assertLessEqual(float((adv-x).abs().max()), .100001)
        result = fixed_cohort_logits(net, x, adv)
        expected = torch.cat([FixedCompanions(net,x,i)(adv[i:i+1]) for i in range(len(x))])
        torch.testing.assert_close(result, expected)
        self.assertGreater(int(result.argmax(1).ne(labels).sum()), 0)
