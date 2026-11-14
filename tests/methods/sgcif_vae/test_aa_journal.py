from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from advpur.common.attacks.autoattack import autoattack
from advpur.methods.sgcif_vae.attacks import fixed_cohort_autoattack


class Decision(nn.Module):
    def forward(self, x):
        z = x.flatten(1).mean(1)-.5
        return torch.stack([20*z,-20*z,torch.full_like(z,-5)],1)


class AAJournalTests(unittest.TestCase):
    def test_interrupted_target_search_resumes_without_repeating_completed_rows(self):
        x,y = torch.full((2,1,4,4),.51),torch.tensor([0,0])
        cfg = dict(norm='linf',epsilon=.1,version='rand',iterations=3,eot=2,restarts=1)
        model = Decision().eval()
        calls = []
        def interrupted(*args, **kwargs):
            calls.append(kwargs['seed'])
            if len(calls) == 2:
                raise RuntimeError('simulated interruption')
            return autoattack(*args, **kwargs)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kw = dict(profile='smoke',seed=11,log_path=root/'aa.log',journal_dir=root/'rows',journal_signature='same')
            with patch('advpur.common.attacks.autoattack.autoattack', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'simulated'):
                    fixed_cohort_autoattack(model,x,y,cfg,**kw)
            self.assertTrue((root/'rows/00000.pt').is_file())
            self.assertFalse((root/'rows/00001.pt').is_file())
            with patch('advpur.common.attacks.autoattack.autoattack', wraps=autoattack) as observed:
                actual,info = fixed_cohort_autoattack(model,x,y,cfg,**kw)
                self.assertEqual(observed.call_count,1)
            expected,_ = fixed_cohort_autoattack(model,x,y,cfg,profile='smoke',seed=11,log_path=root/'reference.log')
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertEqual(info['resumed_rows'],1)
            self.assertGreater(info['resumed_attack_seconds'],0)
            kw['journal_signature'] = 'changed_source_or_model_or_cohort'
            with self.assertRaisesRegex(ValueError,'identity changed'):
                fixed_cohort_autoattack(model,x,y,cfg,**kw)

    def test_corrupted_budget_and_gap_are_rejected(self):
        from advpur.methods.sgcif_vae.aa_journal import AAJournal
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            journal=AAJournal(root,'signature',2)
            original=torch.full((1,1,4,4),.5)
            journal.save(0,original+.2,0,.1,{})
            with self.assertRaisesRegex(ValueError,'budget'):
                journal.load(0,original,torch.tensor(0),.1)
            (root/'00000.pt').rename(root/'00001.pt')
            with self.assertRaisesRegex(ValueError,'gap'):
                AAJournal(root,'signature',2)
