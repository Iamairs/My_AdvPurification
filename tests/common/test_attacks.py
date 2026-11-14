import unittest
import torch
from torch import nn

from advpur.common.attacks.pgd import mean_logits, pgd_eot, project
from advpur.methods.base import ClassifierDefence


class MeanClassifier(nn.Module):
    def forward(self,x):
        z=x.flatten(1).mean(1)-.5
        return torch.stack([-z,z],1)*10


class Quantizer(nn.Module):
    def forward(self,x):return torch.round(x*8)/8


class AttackTests(unittest.TestCase):
    def configuration(self,norm):return dict(epsilon=.3,step_size=.08,steps=6,eot=3,restarts=2,norm=norm,loss='ce',random_start=True)

    def test_attack_changes_correct_decision_within_linf(self):
        x=torch.full((2,1,4,4),.6)
        cfg=self.configuration('linf')
        a=pgd_eot(MeanClassifier(),x,torch.ones(2,dtype=torch.long),cfg)
        self.assertTrue((MeanClassifier()(a).argmax(1)==0).all())
        self.assertLessEqual(float((a-x).abs().max()),.300001)
        self.assertTrue((a>=0).all() and (a<=1).all())

    def test_l2_projection_and_attack_bound(self):
        x=torch.full((2,1,2,2),.6)
        a=pgd_eot(MeanClassifier(),x,torch.ones(2,dtype=torch.long),self.configuration('l2'))
        self.assertTrue(((a-x).flatten(1).norm(dim=1)<=.300001).all())

    def test_bpda_forward_matches_quantized_model_but_has_gradient(self):
        defence=ClassifierDefence(Quantizer(),MeanClassifier())
        x=torch.full((1,1,2,2),.6,requires_grad=True)
        proxy=defence.attack_view('bpda_identity')
        torch.testing.assert_close(proxy(x),defence(x))
        grad=torch.autograd.grad(proxy(x)[0,1],x)[0]
        self.assertGreater(float(grad.abs().sum()),0)
        actual=torch.autograd.grad(defence(x)[0,1],x)[0]
        self.assertEqual(float(actual.abs().sum()),0)

    def test_invalid_threat_rejected(self):
        with self.assertRaises(ValueError):project(torch.ones(1,1,1,1),1,'unknown')

    def test_invalid_predictions_cannot_become_accuracy_decisions(self):
        x = torch.full((1,1,2,2), .6)
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                def invalid_model(images):
                    return torch.full((len(images), 2), value)
                with self.assertRaisesRegex(FloatingPointError, 'prediction logits'):
                    mean_logits(invalid_model, x, repeats=2)
        with self.assertRaisesRegex(FloatingPointError, 'mean prediction logits'):
            mean_logits(lambda images: torch.full((len(images), 2), 2e38), x, repeats=2)
        torch.testing.assert_close(mean_logits(MeanClassifier(), x, repeats=3), MeanClassifier()(x))

    def test_nonfinite_final_attack_iteration_is_rejected_without_backward(self):
        class InvalidAtFinal(MeanClassifier):
            calls = 0
            def forward(self, images):
                self.calls += 1
                logits = super().forward(images)
                return logits if self.calls == 1 else logits * float('nan')
        cfg = {**self.configuration('linf'), 'steps': 1, 'eot': 1, 'restarts': 1}
        with self.assertRaisesRegex(FloatingPointError, 'attack logits'):
            pgd_eot(InvalidAtFinal(), torch.full((1,1,2,2), .6), torch.ones(1,dtype=torch.long), cfg)
