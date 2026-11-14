import json
from pathlib import Path
import tempfile
import unittest

import torch

from advpur.common.evaluation.saved_transfer import SavedTransferInputs


class SavedTransferTests(unittest.TestCase):
    def test_exact_manifest_and_threat_checked_before_batch_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'metrics').mkdir()
            (root / 'adversarial/transfer').mkdir(parents=True)
            case = {'name': 'transfer', 'algorithm': 'pgd', 'target': 'classifier', 'norm': 'linf',
                    'epsilon': 0.1, 'step_size': 0.02, 'steps': 2, 'eot': 1, 'restarts': 1,
                    'random_start': True, 'loss': 'ce'}
            identity = {'sha256': 'model', 'architecture': 'test', 'model_spec': {},
                        'mean': [0.0], 'std': [1.0], 'classes': ['a', 'b'], 'factory_sha256': None}
            torch.save({'sample_ids': ['a', 'b'], 'images': torch.tensor([[[[0.1]]], [[[0.9]]]]),
                        'labels': torch.tensor([0, 1]), 'threat': case, 'data_fingerprint': 'dataset'},
                       root / 'adversarial/transfer/0000000.pt')
            (root / 'metadata.json').write_text(json.dumps({'status': 'completed', 'run_id': 'source',
                'artifacts': {'data': 'dataset', 'blind_attack_classifier': identity}}), encoding='utf-8')
            (root / 'config.resolved.yaml').write_text(
                'attacks:\n- name: transfer\n  algorithm: pgd\n  target: classifier\n  norm: linf\n'
                '  epsilon: 0.1\n  step_size: 0.02\n  steps: 2\n  eot: 1\n  restarts: 1\n'
                '  random_start: true\n  loss: ce\n', encoding='utf-8')

            class Data:
                records = [{'output': 'a'}, {'output': 'b'}]
                def __len__(self): return 2

            source = SavedTransferInputs(root, Data(), 'dataset', [case], identity)
            original = torch.tensor([[[[0.0]]], [[[1.0]]]])
            adv = source.batch('transfer', original, torch.tensor([0, 1]), ['a', 'b'])
            torch.testing.assert_close(adv, torch.tensor([[[[0.1]]], [[[0.9]]]]))
            self.assertEqual(source.provenance['sample_count'], 2)
            with self.assertRaises(ValueError):
                source.batch('transfer', original, torch.tensor([1, 0]), ['a', 'b'])
            with self.assertRaises(ValueError):
                source.batch('transfer', torch.full_like(original, 0.5), torch.tensor([0, 1]), ['a', 'b'])
            with self.assertRaises(ValueError):
                SavedTransferInputs(root, Data(), 'dataset', [{**case, 'epsilon': 0.2}], identity)

    def test_rejects_source_with_different_classifier(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'metadata.json').write_text(json.dumps({'status': 'completed', 'run_id': 'source',
                'artifacts': {'data': 'dataset', 'blind_attack_classifier': {'sha256': 'old'}}}), encoding='utf-8')
            (root / 'config.resolved.yaml').write_text('attacks: []\n', encoding='utf-8')
            class Data:
                records = []
                def __len__(self): return 0
            with self.assertRaises(ValueError):
                SavedTransferInputs(root, Data(), 'dataset', [], {'sha256': 'new'})


if __name__ == '__main__':
    unittest.main()
