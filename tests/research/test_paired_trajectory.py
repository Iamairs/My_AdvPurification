import unittest
import copy
import tempfile
from pathlib import Path

import torch
from torch import nn

from advpur.common.config import load_config
from advpur.research.sar_structure.paired_trajectory import (
    CorrectedScoreModel, TrajectoryResidual, integrate_interval, paired_objective,
    sample_drive, initial_state, euler_states, paired_states,
)
from advpur.methods.diffpure.sde import SDEPurifier
from advpur.research.sar_structure.paired_study import split_validation, selection, prefix_cache


class TinyScore(nn.Module):
    def forward(self, image, timesteps, **kwargs):
        return torch.cat((image * 0.1, torch.zeros_like(image)), dim=1)


class BrownianDrift(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def f(self, time, state):
        return torch.ones_like(state) * time

    def g(self, time, state):
        return torch.ones_like(state) * 0.2


class PairedTrajectoryTests(unittest.TestCase):
    def test_prefix_cache_safe_roundtrip_reuses_identical_states_and_noise(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'base.pt').write_bytes(b'fixture')
            (root/'manifest.json').write_text('{}',encoding='utf-8')
            clean=torch.full((1,8,8),.5)
            class Pairs:
                def __init__(self):self.root=root
                def __getitem__(self,index):return clean,clean+.01,0,f'train/a/{index}.png'
            sampling={'noise_steps':20,'resize_to_model':False,'sde':{'gradient':'direct'}}
            p=SDEPurifier(TinyScore(),{'in_channels':1,'image_size':8,'learn_sigma':True},sampling)
            config={'diffusion':{'checkpoint':str(root/'base.pt')},'purification':sampling,
                    'research_paired_trajectory':{'interval':[8,0]}}
            args=(config,root,p,Pairs(),[0,1],1,42,torch.device('cpu'))
            first=prefix_cache(*args)
            second=prefix_cache(*args)
            for a,b in zip(first[:2],second[:2]):torch.testing.assert_close(a,b,rtol=0,atol=0)
            for field in ('times','increments','noise'):
                torch.testing.assert_close(getattr(first[2],field),getattr(second[2],field),rtol=0,atol=0)
            for a,b in zip(first[3],second[3]):torch.testing.assert_close(a,b,rtol=0,atol=0)
            saved=torch.load(next((root/'prefix_cache').glob('*.pt')),weights_only=True)
            self.assertIs(type(saved['identity']['torch']),str)

    def test_diagnostic_and_confirmation_are_stratified_disjoint_and_stable(self):
        data=type('Dataset',(),{'classes':['a','b'],'records':[
            {'class':label,'output':f'val/{label}/{i}.png'} for label in ['a','b'] for i in range(7)]})()
        result=split_validation(data)
        self.assertEqual(result,split_validation(data))
        self.assertEqual(len(result['diagnostic']),6)
        self.assertEqual(len(result['confirmation']),8)
        self.assertFalse(set(result['diagnostic']) & set(result['confirmation']))
        self.assertEqual(set(result['diagnostic']) | set(result['confirmation']),set(range(14)))

    def test_interval_selection_requires_both_seeds_and_residual(self):
        rows=[]
        for length in (8,16,24):
            for seed in (1,2):
                for segment,start,end in [('early',1.,.7),('middle',.6,.5),('late',.4,.39)]:
                    rows.append(dict(seed=seed,length=length,segment=segment,start=start,end=end))
        self.assertEqual(selection(rows,[1,2])['interval'],[16,0])
        for row in rows:
            if row['seed']==2 and row['segment']=='late':row['end']=.001
        self.assertFalse(selection(rows,[1,2])['supported'])

    def test_pixel_domain_reconstruction_and_floor(self):
        clean=torch.zeros(1,1,4,4)
        adv=clean.clone()
        cp=torch.full((3,1,1,4,4),-0.8)
        ap=cp.clone()
        loss,parts=paired_objective(cp,ap,clean,adv,(16,0),torch.ones(1000),.1,
                                   mode='interval',times=torch.tensor([.984,.992,.99999]))
        self.assertAlmostEqual(float(parts['reconstruction']),.01,places=6)
        self.assertEqual(float(parts['pair']),0.)
        self.assertTrue(torch.isfinite(loss))

    def test_optimizer_reload_reproduces_next_trajectory_update(self):
        shape={'in_channels':1,'image_size':8,'learn_sigma':True}
        sampling={'noise_steps':20,'resize_to_model':False,'sde':{'gradient':'direct'}}
        branch=TrajectoryResidual(width=4)
        p=SDEPurifier(CorrectedScoreModel(TinyScore(),branch,20,(8,0)),shape,sampling)
        optimizer=torch.optim.AdamW(branch.parameters(),lr=1e-4)
        clean=torch.rand(2,1,8,8);adv=(clean+.01).clamp(0,1)
        def update(purifier,optim):
            optim.zero_grad(set_to_none=True)
            cp,ap,ts=paired_states(purifier,clean,adv,entropy=42,interval=(8,0))
            loss,_=paired_objective(cp,ap,clean,adv,(8,0),purifier.rev_vpsde.alphas_cumprod,
                                    .1,mode='interval',times=ts)
            loss.backward();optim.step()
        update(p,optimizer)
        saved=copy.deepcopy({'branch':branch.state_dict(),'optimizer':optimizer.state_dict()})
        update(p,optimizer)
        resumed=TrajectoryResidual(width=4);resumed.load_state_dict(saved['branch'])
        rp=SDEPurifier(CorrectedScoreModel(TinyScore(),resumed,20,(8,0)),shape,sampling)
        ro=torch.optim.AdamW(resumed.parameters(),lr=1e-4);ro.load_state_dict(saved['optimizer'])
        update(rp,ro)
        for key,value in branch.state_dict().items():
            torch.testing.assert_close(value,resumed.state_dict()[key],rtol=0,atol=0)

    def test_research_config_is_separate_from_method_config(self):
        config = load_config("configs/experiments/research/sar_structure/mstar_paired_trajectory.yaml")
        self.assertEqual(config["method"], "diffpure")
        self.assertEqual(config["research_paired_trajectory"]["interval"], [16, 0])
        self.assertEqual(config["purification"]["sampler"], "sde")

    def test_zero_initialized_residual_preserves_base_output(self):
        base = TinyScore()
        residual = TrajectoryResidual(width=4)
        model = CorrectedScoreModel(base, residual, 120, (16, 0))
        image = torch.randn(2, 1, 8, 8)
        output = model(image, torch.tensor([15, 10]))
        torch.testing.assert_close(output, base(image, torch.tensor([15, 10])))

    def test_gate_uses_forward_noise_time_and_keeps_variance(self):
        residual = TrajectoryResidual(width=4)
        nn.init.constant_(residual.net[-1].bias, 1)
        base = TinyScore()
        model = CorrectedScoreModel(base, residual, 120, (16, 0))
        image = torch.rand(3, 1, 4, 4)
        t = torch.tensor([120, 16, 0])
        expected = base(image, t)
        output = model(image, t)
        torch.testing.assert_close(output[0], expected[0])
        torch.testing.assert_close(output[1:, :1], expected[1:, :1]+1)
        torch.testing.assert_close(output[:, 1:], expected[:, 1:])

    def test_full_replay_split_replay_and_original_solver_match(self):
        shape = {'in_channels':1, 'image_size':8, 'learn_sigma':True}
        sampling = {'noise_steps':20, 'resize_to_model':False,
                    'sde':{'gradient':'direct', 'dt':.001}}
        purifier = SDEPurifier(TinyScore(), shape, sampling)
        image = torch.rand(2, 1, 8, 8)
        drive = sample_drive(purifier, image, 17)
        state = initial_state(purifier, image, drive.noise)
        with torch.no_grad():
            original = purifier(image, noise=drive.noise, brownian_entropy=17)
            full = euler_states(purifier, state, drive)
            split = euler_states(purifier, full[12], drive, start=12)
        torch.testing.assert_close((full[-1]+1)/2, original, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(split[-1], full[-1], atol=0, rtol=0)

    def test_multistep_gradient_reaches_branch_not_base(self):
        base = nn.Conv2d(1, 2, 1)
        class Timed(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = base
            def forward(self, x, t):
                return self.layer(x)
        residual = TrajectoryResidual(width=4)
        model = CorrectedScoreModel(Timed(), residual, 20, (8, 0))
        p = SDEPurifier(model, {'in_channels':1,'image_size':8,'learn_sigma':True},
                       {'noise_steps':20,'resize_to_model':False,'sde':{'gradient':'direct'}})
        clean = torch.rand(2, 1, 8, 8)
        adv = (clean+.01).clamp(0,1)
        cp, ap, times = paired_states(p, clean, adv, entropy=18, interval=(8,0))
        loss, _ = paired_objective(cp,ap,clean,adv,(8,0),p.rev_vpsde.alphas_cumprod,.1,
                                   mode='interval',times=times)
        loss.backward()
        self.assertGreater(float(residual.net[-1].weight.grad.norm()), 0)
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in residual.parameters()))
        self.assertTrue(all(v.grad is None for v in base.parameters()))

    def test_shared_brownian_path_preserves_paired_difference(self):
        purifier = type("P", (), {"rev_vpsde": BrownianDrift(), "dt": 0.001})()
        clean = torch.zeros(2, 1, 3, 3)
        adv = clean + 0.1
        clean_path, times = integrate_interval(purifier, clean, 0.2, 0.23, entropy=19)
        adv_path, _ = integrate_interval(purifier, adv, 0.2, 0.23, entropy=19)
        torch.testing.assert_close(adv_path - clean_path, torch.full_like(adv_path, 0.1), atol=2e-6, rtol=0)
        self.assertEqual(len(times), len(clean_path))

    def test_interval_pair_objective_backpropagates_and_separates_controls(self):
        clean = torch.zeros(2, 1, 4, 4)
        adv = clean + 0.02
        parameter = nn.Parameter(torch.tensor(0.4))
        clean_path = torch.stack([clean, clean + parameter * 0.1, clean + parameter * 0.2])
        adv_path = torch.stack([adv, adv + parameter * 0.1, adv + parameter * 0.25])
        alpha = torch.linspace(0.1, 1, 20)
        times = torch.tensor([0.984, 0.992, 0.99999])
        b1, p1 = paired_objective(clean_path, adv_path, clean, adv, (16, 0), alpha, 0,
                                  mode="reconstruction", times=times)
        b2, p2 = paired_objective(clean_path, adv_path, clean, adv, (16, 0), alpha, 0.1,
                                  mode="endpoint", times=times)
        b3, p3 = paired_objective(clean_path, adv_path, clean, adv, (16, 0), alpha, 0.1,
                                  mode="interval", times=times)
        self.assertEqual(float(p1["pair"]), 0)
        self.assertGreater(float(p2["pair"]), 0)
        self.assertNotEqual(float(p3["pair"]), float(p2["pair"]))
        self.assertGreater(float(p3["pair"]), 0)
        b3.backward()
        self.assertIsNotNone(parameter.grad)
        self.assertTrue(torch.isfinite(parameter.grad))
        self.assertGreater(float(parameter.grad.abs()), 0)
        self.assertGreater(float(b2), float(b1))
        self.assertNotEqual(float(b3), float(b2))


if __name__ == "__main__":
    unittest.main()
