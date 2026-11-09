import unittest
import torch
from torch import nn

from advpur.common.attacks.pgd import pgd_eot, project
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
