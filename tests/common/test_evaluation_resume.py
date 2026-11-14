"""Interrupted evaluations must preserve tensor evidence, not only metric rows."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from advpur.common.artifacts import file_hash, seed_everything
from advpur.common.config import load_config
from advpur.common.evaluation.evaluate import evaluate, restore_completed_artifacts
from advpur.methods.base import ClassifierDefence
from tests.helpers import make_rgb_folder


class Interrupted(Exception):
    pass


class MemoryRun:
    def __init__(self, path, interrupt=False):
        self.path, self.interrupt = path, interrupt
        for part in ('metrics', 'samples', 'logs'):
            (path / part).mkdir(parents=True, exist_ok=True)
        self.meta = {'source_sha256': 'fixture', 'artifacts': {}}

    def record(self, key, value):
        self.meta['artifacts'][key] = value

    def log(self, **values):
        if self.interrupt:
            raise Interrupted()


class MeanClassifier(nn.Module):
    def forward(self, x):
        score = x.flatten(1).mean(1) - .5
        return torch.stack((-score, score), 1)


class EvaluationResumeTests(unittest.TestCase):
    def test_partial_resume_matches_continuous_predictions_and_all_artifact_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_rgb_folder(root / 'images')
            cfg = load_config('configs/experiments/diffpure/smoke.yaml')
            cfg.update(method='shared', resources={}, limits={'train':None,'val':None,'test':None})
            cfg['dataset'] = {'type':'imagefolder','root':str(root/'images'),'name':'fixture',
                              'version':'fixture','channels':3,'image_size':16}
            cfg['evaluation'].update(batch_size=1, save_samples=2, save_adversarial_tensors=True)
            cfg['attacks'] = [dict(name='pgd_fixture', algorithm='pgd', target='defence', gradient='exact',
                                  norm='linf', epsilon=8/255, step_size=2/255, steps=2,
                                  eot=1, restarts=1, random_start=True, loss='ce')]
            system = ClassifierDefence(nn.Identity(), MeanClassifier()).eval().requires_grad_(False)
            with patch('advpur.common.evaluation.evaluate.make_system', return_value=(system, {})):
                seed_everything(7)
                continuous = MemoryRun(root/'continuous')
                expected = evaluate(cfg, continuous, torch.device('cpu'))
                seed_everything(7)
                partial = MemoryRun(root/'partial', interrupt=True)
                with self.assertRaises(Interrupted):
                    evaluate(cfg, partial, torch.device('cpu'))
                (partial.path/'metadata.json').write_text(json.dumps(partial.meta), encoding='utf-8')
                # Only the first batch is a completed transaction. An unfinished
                # extra attack file must not be mistaken for a completed batch.
                (partial.path/'adversarial/pgd_fixture/0000001.pt').write_bytes(b'incomplete')
                resumed_cfg = copy.deepcopy(cfg)
                resumed_cfg['evaluation']['resume_from'] = str(partial.path)
                resumed = MemoryRun(root/'resumed')
                result = evaluate(resumed_cfg, resumed, torch.device('cpu'))
            self.assertEqual(expected['count'], result['count'])
            self.assertEqual(expected['empirical_union_accuracy'], result['empirical_union_accuracy'])
            self.assertEqual(resumed.meta['artifacts']['resume']['adversarial_shards_restored'], 1)
            self.assertEqual(file_hash(continuous.path/'metrics/per_sample.csv'), file_hash(resumed.path/'metrics/per_sample.csv'))
            for original in (continuous.path/'adversarial').rglob('*.pt'):
                restored = resumed.path/original.relative_to(continuous.path)
                a = torch.load(original, map_location='cpu', weights_only=True)
                b = torch.load(restored, map_location='cpu', weights_only=True)
                for key in ('images','labels'):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                self.assertEqual(a['sample_ids'], b['sample_ids'])
            for original in (continuous.path/'samples').rglob('*.png'):
                self.assertEqual(file_hash(original), file_hash(resumed.path/original.relative_to(continuous.path)))

    def test_completed_batch_missing_its_tensor_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaisesRegex(ValueError, 'missing its adversarial tensor'):
                restore_completed_artifacts(root/'previous', root/'next',
                                            {'save_adversarial_tensors':True}, [{'name':'pgd'}], 1)
