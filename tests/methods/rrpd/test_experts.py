import unittest
import torch
from torch import nn

from advpur.methods.rrpd.experts import ExpertEnsemble


class Expert(nn.Module):
    def __init__(self,factor):super().__init__();self.factor=factor
    def forward(self,x):
        z=x.flatten(1).mean(1)*self.factor
        return torch.stack([z,-z],1)


class RRPDTests(unittest.TestCase):
    def test_official_weight_and_extra_scale(self):
        x=torch.ones(3,1,2,2)
        model=ExpertEnsemble([Expert(1),Expert(3)],random_weights=True,scale='official')
        torch.manual_seed(8);actual=model(x)
        torch.manual_seed(8);weights=torch.rand(2);weights/=weights.sum()
        expected=(weights[0]*Expert(1)(x)+weights[1]*Expert(3)(x))/2
        torch.testing.assert_close(actual,expected)

    def test_fresh_random_weights_and_shared_batch_semantics(self):
        x=torch.ones(3,1,2,2)
        model=ExpertEnsemble([Expert(1),Expert(3)])
        first,second=model(x),model(x)
        self.assertFalse(torch.equal(first,second))
        torch.testing.assert_close(first[0],first[1])

    def test_expert_fusion_input_gradient(self):
        x=torch.ones(2,1,2,2,requires_grad=True)
        model=ExpertEnsemble([Expert(1),Expert(3)],random_weights=False)
        gradient=torch.autograd.grad(model(x)[:,0].sum(),x)[0]
        self.assertGreater(float(gradient.norm()),0)

    def test_probability_fusion_is_log_probability(self):
        x=torch.ones(2,1,2,2)
        model=ExpertEnsemble([Expert(1),Expert(3)],random_weights=False,fusion='probabilities',scale='normalized')
        expected=(Expert(1)(x).softmax(1)+Expert(3)(x).softmax(1))/2
        torch.testing.assert_close(model(x).exp(),expected)
