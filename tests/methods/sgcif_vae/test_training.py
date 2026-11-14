import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from advpur.common.artifacts import seed_everything, file_hash
from advpur.common.config import load_config
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.evaluation.evaluate import evaluate
from advpur.methods.factory import make_system
from advpur.methods.sgcif_vae.model import OFFICIAL_CLASSES
from advpur.methods.sgcif_vae.source import SOURCE
from advpur.methods.sgcif_vae.train import train


class StopAfterEpochOne(Exception):
    pass


class TestRun:
    def __init__(self, path, interrupt=False):
        self.path, self.id, self.interrupt = path, path.name, interrupt
        for folder in ('checkpoints', 'metrics', 'logs', 'samples'):
            (path/folder).mkdir(parents=True, exist_ok=True)
        self.meta = {'source_sha256': 'test-code-identity', 'artifacts': {}}
        self.logs = []

    def record(self, key, value):
        self.meta['artifacts'][key] = value

    def log(self, **record):
        self.logs.append(record)

    def checkpoint(self, name, payload):
        path = self.path/'checkpoints'/f'{name}.pt'
        torch.save(payload, path)
        if self.interrupt and name == 'last' and payload['epoch'] == 1:
            raise StopAfterEpochOne()
        return path


def fixture(root):
    rng, records = np.random.default_rng(22), []
    for split, count in (('train',4), ('val',2), ('test',2)):
        for i in range(count):
            relative = f'{split}/image{i}.png'
            path = root/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(20, 200, (128,128), dtype=np.uint8)).save(path)
            records.append({'output': relative, 'class': OFFICIAL_CLASSES[i], 'model_split': split})
    (root/'conversion_manifest.json').write_text(json.dumps({
        'class_names': OFFICIAL_CLASSES, 'class_to_index': {name:i for i,name in enumerate(OFFICIAL_CLASSES)},
        'dataset_version': 'sgcif_test_fixture', 'records': records}), encoding='utf-8')


@unittest.skipUnless((SOURCE/'training/model/sgcif/sg.py').is_file(), 'Restore pinned sources first')
class TrainingTests(unittest.TestCase):
    def test_joint_training_resume_exactly_and_evaluate_without_external_classifier(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root/'data'; data.mkdir(); fixture(data)
            config = load_config('configs/sgcif_vae/smoke.yaml')
            config['dataset'].update(root=str(data), version='sgcif_test_fixture')
            config['resources'] = {}
            config['limits'] = {'train': None, 'val': None, 'test': None}
            config['classifier']['checkpoint'] = 'nonexistent_base_classifier.pt'
            seed_everything(config['seed'])
            complete = TestRun(root/'complete')
            train(config, complete, torch.device('cpu'))
            expected = torch.load(complete.path/'checkpoints/last.pt', map_location='cpu', weights_only=True)
            seed_everything(config['seed'])
            interrupted = TestRun(root/'interrupted', interrupt=True)
            with self.assertRaises(StopAfterEpochOne):
                train(config, interrupted, torch.device('cpu'))
            resumed_cfg = copy.deepcopy(config)
            resumed_cfg['sgcif_training']['resume'] = str(interrupted.path/'checkpoints/last.pt')
            resumed = TestRun(root/'resumed')
            train(resumed_cfg, resumed, torch.device('cpu'))
            actual = torch.load(resumed.path/'checkpoints/last.pt', map_location='cpu', weights_only=True)
            self.assertEqual(actual['epoch'], 2)
            self.assertEqual(actual['scheduler'], expected['scheduler'])
            for name in expected['state_dict']:
                torch.testing.assert_close(actual['state_dict'][name], expected['state_dict'][name], rtol=0, atol=0)
            self.assertEqual(resumed.logs[-1]['total'], complete.logs[-1]['total'])
            config['sgcif_vae']['checkpoint'] = str(complete.path/'checkpoints/best.pt')
            config['attacks'].append(dict(name='aa_fixed_smoke', algorithm='autoattack', target='defence',
                gradient='exact', batch_semantics='individual_fixed_clean_companions', norm='linf',
                epsilon=8/255, version='rand', iterations=2, eot=1, restarts=1))
            evaluation_run = TestRun(root/'evaluation')
            result = evaluate(config, evaluation_run, torch.device('cpu'))
            self.assertEqual(result['count'], 2)
            self.assertTrue((evaluation_run.path/'metrics/per_sample.csv').is_file())
            self.assertEqual(result['batch_semantics']['nominal_batch_size'], 2)
            raw = list((evaluation_run.path/'samples').glob('*/*__raw_xi.pt'))
            self.assertEqual(len(raw), 2)
            self.assertEqual(tuple(torch.load(raw[0], weights_only=True)['xi'].shape), (1,1,128,128))
            fp = dataset_fingerprint(make_dataset(config,'test'))
            wrong = copy.deepcopy(config)
            wrong['sgcif_training']['attack']['epsilon'] = 8/255
            with self.assertRaisesRegex(ValueError, 'protocol differs'):
                make_system(wrong, torch.device('cpu'), OFFICIAL_CLASSES, fp)
            (evaluation_run.path/'metadata.json').write_text(json.dumps(evaluation_run.meta), encoding='utf-8')
            resume_eval = copy.deepcopy(config)
            resume_eval['evaluation']['resume_from'] = str(evaluation_run.path)
            resumed_eval = TestRun(root/'evaluation_resumed')
            second = evaluate(resume_eval, resumed_eval, torch.device('cpu'))
            self.assertEqual(result['empirical_union_accuracy'], second['empirical_union_accuracy'])
            self.assertEqual(result['attacks'], second['attacks'])
            self.assertIn('attack_implementation_aa_fixed_smoke', resumed_eval.meta['artifacts'])
            for folder in ('adversarial', 'samples'):
                artifacts = [p for p in (evaluation_run.path/folder).rglob('*') if p.is_file()]
                self.assertTrue(artifacts)
                for original in artifacts:
                    restored = resumed_eval.path/original.relative_to(evaluation_run.path)
                    self.assertEqual(file_hash(original), file_hash(restored))
