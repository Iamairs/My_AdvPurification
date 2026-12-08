import unittest
from types import SimpleNamespace

import torch
from torch import nn

from advpur.research.sar_structure.clean_preservation import split_validation,stable_flip,x0_estimate
from advpur.methods.diffpure.sde import SDEPurifier
from advpur.research.sar_structure.clean_training import matched_noise,matched_objective,slot_loss,draw_batch
from advpur.common.models.upstream import guided_package
from advpur.methods.diffpure.asc_supervision import ASCObjective
from advpur.common.config import load_config


class CleanPreservationTests(unittest.TestCase):
    def test_zero_perturbation_preserves_gaussian_in_both_paths(self):
        _,factory=guided_package()
        process=factory.create_gaussian_diffusion(steps=1000,learn_sigma=True)
        clean=torch.rand(2,1,8,8);noise=torch.randn_like(clean);times=torch.tensor([0,119])
        for path in ('direct','adbm_bridge'):
            torch.testing.assert_close(matched_noise(process,clean,clean,noise,times,path),noise,rtol=0,atol=0)

    def test_direct_bridge_slots_match_historical_losses_and_gradients(self):
        _,factory=guided_package()
        process=factory.create_gaussian_diffusion(steps=1000,learn_sigma=True)
        class Net(nn.Module):
            def __init__(self):
                super().__init__();self.conv=nn.Conv2d(1,2,1)
            def forward(self,x,t):return self.conv(x)
        model=Net()
        clean=torch.rand(2,1,8,8);observed=clean+.01
        cfg=load_config('configs/experiments/research/sar_structure/mstar_bridge_train.yaml',[
            'diffusion.checkpoint=fixture.pt','asc_training.adversarial_pairs=fixture'])
        for path in ('direct','adbm_bridge'):
            cfg['asc_training']['paired_trajectory']=path
            objective=ASCObjective(cfg)
            torch.manual_seed(51)
            historical,_=objective(model,process,(clean,observed),torch.device('cpu'))
            torch.manual_seed(51)
            times=torch.randint(120,(len(clean),));noise=torch.randn_like(clean)
            actual=slot_loss(model,process,clean,observed,times,noise,path)
            torch.testing.assert_close(actual,historical.mean(),rtol=0,atol=0)
        times=torch.tensor([10,80]);noise=torch.randn_like(clean)
        total,parts=matched_objective(model,process,clean,observed,times,noise,'d1')
        auxiliary=slot_loss(model,process,clean[1:],clean[1:],times[1:],noise[1:],'direct')
        torch.testing.assert_close(parts['auxiliary'],auxiliary,rtol=0,atol=0)
        gs=torch.autograd.grad(total,tuple(model.parameters()),retain_graph=True)
        main_grads=torch.autograd.grad(parts['main'],tuple(model.parameters()),retain_graph=True)
        aux_grads=torch.autograd.grad(parts['auxiliary'],tuple(model.parameters()))
        for g,m,a in zip(gs,main_grads,aux_grads):torch.testing.assert_close(g,.75*m+.25*a)

    def test_slots_ids_times_and_noise_are_reproducible(self):
        class Data:
            def __len__(self):return 20
            def __getitem__(self,i):
                x=torch.full((1,8,8),i/20)
                return x,x+.01,0,f'train/a/{i}'
        first=draw_batch(Data(),3,51,torch.device('cpu'))
        replay=draw_batch(Data(),3,51,torch.device('cpu'))
        self.assertEqual(first[-1],replay[-1])
        for a,b in zip(first[:-1],replay[:-1]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_split_is_two_to_one_disjoint_and_deterministic(self):
        data=SimpleNamespace(classes=['a','b'],records=[
            {'class':c,'output':f'val/{c}/{i}'} for c in ['a','b'] for i in range(9)])
        split=split_validation(data)
        self.assertEqual(split,split_validation(data))
        self.assertEqual(len(split['diagnostic']),12)
        self.assertEqual(len(split['confirmation']),6)
        self.assertFalse(set(split['diagnostic'])&set(split['confirmation']))
        self.assertEqual(set(range(18)),set(split['diagnostic']+split['confirmation']))

    def test_stable_flip_excludes_transient_and_identifies_final_only(self):
        self.assertEqual(stable_flip([1,0,0,0],[0,8,16,120])['stable_flip_stage'],8)
        transient=stable_flip([1,0,0,1],[0,8,16,120])
        self.assertIsNone(transient['stable_flip_stage'])
        self.assertTrue(transient['recovered'])
        final=stable_flip([1,1,1,0],[0,8,16,120])
        self.assertIsNone(final['stable_flip_stage'])
        self.assertTrue(final['final_only_flip'])

    def test_estimated_x0_uses_original_forward_clock_and_learned_variance_split(self):
        class Model(nn.Module):
            def forward(self,x,t):
                self.time=t
                return torch.cat([torch.ones_like(x)*.2,torch.ones_like(x)*100],dim=1)
        model=Model()
        p=SDEPurifier(model,{'image_size':8,'in_channels':1,'learn_sigma':True},
                      {'noise_steps':120,'resize_to_model':False})
        x=torch.ones(2,1,8,8)*.3
        solver_time=torch.tensor(.92)
        output,t=x0_estimate(p,x,solver_time)
        self.assertTrue(torch.equal(t,((1-solver_time).expand(2)*1000).long()))
        a=p.rev_vpsde.alphas_cumprod[t][:,None,None,None]
        torch.testing.assert_close(output,(x-(1-a).sqrt()*.2)/a.sqrt())


if __name__=='__main__':unittest.main()
