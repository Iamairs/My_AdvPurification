from pathlib import Path
import tempfile
import unittest
import torch

from advpur.common.config import load_config
from advpur.methods.diffpure.score_model import load_score_model
from advpur.methods.factory import make_purifier


class ScoreTests(unittest.TestCase):
    def test_original_ncsnpp_sde_preserves_input_gradient(self):
        config=load_config('configs/experiments/diffpure/smoke_sde_score.yaml')
        purifier,info=make_purifier(config,'cpu')
        x=torch.full((1,1,32,32),.5,requires_grad=True)
        gradient=torch.autograd.grad(purifier(x).sum(),x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()),0)
        self.assertEqual(info['backend'],'original_score_sde')

    def test_original_score_checkpoint_ema_is_applied(self):
        config=load_config('configs/experiments/diffpure/smoke_sde_score.yaml')
        model,_,_,_,_=load_score_model(config,'cpu')
        shadows=[p.detach().clone()+.002 for p in model.parameters()]
        state={'model':model.state_dict(),'ema':{'decay':.9999,'num_updates':1,'shadow_params':shadows},'step':1}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'checkpoint.pth';torch.save(state,path)
            config['diffusion']['checkpoint']=str(path)
            restored,info,_,_,_=load_score_model(config,'cpu')
            for actual,expected in zip(restored.parameters(),shadows):
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            self.assertTrue(info['ema_loaded'])
