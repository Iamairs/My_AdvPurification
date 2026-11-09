import unittest
import torch
from torch import nn
from advpur.common.attacks.autoattack import autoattack


class ThreeClass(nn.Module):
    def forward(self,x):
        z=x.flatten(1).mean(1)-.5
        return torch.stack([z*20,-z*20,torch.zeros_like(z)-5],1)


class AATests(unittest.TestCase):
    def test_official_randomized_preset_executes_and_respects_budget(self):
        x=torch.full((2,1,4,4),.51);y=torch.zeros(2,dtype=torch.long)
        config={'norm':'linf','epsilon':.1,'version':'rand','iterations':4,'eot':2,'restarts':1}
        adversarial,info=autoattack(ThreeClass(),x,y,config,profile='smoke',seed=5)
        self.assertEqual(info['attacks'],['apgd-ce','apgd-dlr'])
        self.assertTrue((adversarial-x).abs().max()<=.100001)
        self.assertGreater(int(ThreeClass()(adversarial).argmax(1).ne(y).sum()),0)

    def test_weakened_formal_aa_rejected(self):
        with self.assertRaises(ValueError):
            autoattack(ThreeClass(),torch.full((1,1,4,4),.51),torch.zeros(1,dtype=torch.long),
                       {'norm':'linf','epsilon':.1,'iterations':2},profile='benchmark',seed=5)

    def test_random_aa_can_backpropagate_through_original_sde(self):
        from advpur.methods.diffpure.sde import SDEPurifier
        from advpur.methods.base import ClassifierDefence
        class Noise(nn.Module):
            def forward(self,x,t,**kwargs):return torch.cat([.1*x,torch.zeros_like(x)],1)
        model_config={'in_channels':1,'image_size':32,'learn_sigma':True}
        purifier=SDEPurifier(Noise(),model_config,{'noise_steps':2,'sampler':'sde','sde':{'gradient':'adjoint'}})
        system=ClassifierDefence(purifier,ThreeClass()).eval()
        x=torch.full((1,1,32,32),.51);y=torch.zeros(1,dtype=torch.long)
        adversarial,_=autoattack(system,x,y,{'norm':'linf','epsilon':.1,'version':'rand','iterations':4,'eot':2,'restarts':1},profile='smoke',seed=5)
        self.assertGreater(float((adversarial-x).abs().max()),0)
        self.assertEqual(int(system(adversarial).argmax(1)[0]),1)
