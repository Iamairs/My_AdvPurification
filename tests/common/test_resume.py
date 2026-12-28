from pathlib import Path
import tempfile
import unittest
import copy
import json
import os
from unittest.mock import patch
import torch

from advpur.common.data import MstarDataset
from advpur.common.training.state import batches_from_step,rng_state,restore_rng
from advpur.common.training.state import validate_resume_config
from advpur.common.artifacts import seed_everything
from advpur.common.config import load_config
from tests.helpers import make_mstar


class ResumeTests(unittest.TestCase):
    def test_checkpoint_flushes_data_before_replacing_model_and_registry(self):
        from advpur.common.artifacts import Run, file_hash
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = Run.__new__(Run)
            run.config = {"paths": {"checkpoints": temp}, "method": "diffpure", "profile": "smoke"}
            run.path, run.id = root, "resume"
            (root/"checkpoints").mkdir()
            events = []
            replace = os.replace

            def rename(source, target):
                events.append(Path(target).suffix)
                replace(source, target)

            with patch("advpur.common.artifacts.run.os.fsync", side_effect=lambda fd: events.append("sync")), \
                    patch("advpur.common.artifacts.run.os.replace", side_effect=rename):
                path = run.checkpoint("last", {"format": "smoke", "step": 4, "w": torch.ones(3)})
            self.assertEqual(events, ["sync", ".pt", "sync", ".json"])
            index = root/"registry/diffpure/resume__last.json"
            self.assertEqual(json.loads(index.read_text(encoding="utf-8"))["sha256"], file_hash(path))
            self.assertEqual(torch.load(path, weights_only=True)["step"], 4)
            with patch("advpur.common.artifacts.run.os.fsync", side_effect=OSError("disk unavailable")):
                with self.assertRaises(OSError):
                    run.checkpoint("last", {"step": 5})
            self.assertEqual(torch.load(path, weights_only=True)["step"], 4)
            self.assertEqual(json.loads(index.read_text(encoding="utf-8"))["sha256"], file_hash(path))

    def test_mid_epoch_batch_sequence_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_mstar(root)
            data=MstarDataset(root,'train',expected_size=16)
            batches=batches_from_step(data,{'batch_size':2,'workers':0},10)
            next(batches)
            expected=next(batches)[2]
            resumed=batches_from_step(data,{'batch_size':2,'workers':0},10,start_step=1)
            self.assertEqual(list(expected),list(next(resumed)[2]))

    def test_rng_state_round_trip(self):
        saved=rng_state()
        expected=torch.randn(8)
        restore_rng(saved)
        torch.testing.assert_close(torch.randn(8),expected)

    def test_resume_rejects_changed_optimizer_and_profile(self):
        config=load_config('configs/experiments/diffpure/smoke.yaml')
        saved={'training_config':copy.deepcopy(config)}
        changed=copy.deepcopy(config);changed['training']['lr'] *= 2
        with self.assertRaisesRegex(ValueError,'section changed'):
            validate_resume_config(saved,changed,['training'])
        changed=copy.deepcopy(config);changed['profile']='benchmark'
        with self.assertRaisesRegex(ValueError,'profile'):
            validate_resume_config(saved,changed,['training'])

    def test_resume_accepts_new_total_steps(self):
        config=load_config('configs/experiments/diffpure/smoke.yaml')
        changed=copy.deepcopy(config);changed['training']['max_steps']=3
        validate_resume_config({'training_config':config},changed,['training'])

    def test_real_diffusion_resumed_update_matches_continuous_training(self):
        from advpur.common.training.diffusion import train_diffusion
        from torch.utils.data import TensorDataset
        class MemoryRun:
            task='train_diffusion';id='test'
            def __init__(self,path):
                self.path=path
                self.meta={'artifacts':{'data_train':{'id':'train'},'data_val':{'id':'val'}}}
            def record(self,key,value):self.meta['artifacts'][key]=value
            def log(self,**kwargs):pass
            def checkpoint(self,name,payload):
                self.path.mkdir(parents=True,exist_ok=True)
                torch.save(payload,self.path/(name+'.pt'))
        config=load_config('configs/experiments/diffpure/smoke.yaml')
        config['training']['max_steps']=3
        # Real UNet, GaussianDiffusion loss, AdamW, EMA and validation; fixed tensors.
        data=TensorDataset(torch.linspace(0,1,4*32*32).reshape(4,1,32,32),torch.zeros(4,dtype=torch.long))
        with tempfile.TemporaryDirectory() as temp, patch('advpur.common.training.diffusion.training_datasets',return_value=(data,data)):
            path=Path(temp)
            seed_everything(config['seed'])
            train_diffusion(config,MemoryRun(path/'continuous'),torch.device('cpu'))
            partial=copy.deepcopy(config);partial['training']['max_steps']=2
            seed_everything(config['seed'])
            train_diffusion(partial,MemoryRun(path/'partial'),torch.device('cpu'))
            resumed=copy.deepcopy(config);resumed['training']['resume']=str(path/'partial/last.pt')
            train_diffusion(resumed,MemoryRun(path/'resumed'),torch.device('cpu'))
            full=torch.load(path/'continuous/last.pt',weights_only=True)
            actual=torch.load(path/'resumed/last.pt',weights_only=True)
            for name in ('state_dict','ema_state_dict'):
                for key in full[name]:
                    torch.testing.assert_close(actual[name][key],full[name][key],rtol=0,atol=0)
