from pathlib import Path
import json
import tempfile
import unittest

import torch

from advpur.common.models.classifier import MstarClassifier, classifier_payload, load_classifier
from advpur.common.models.diffusion import load_diffusion
from advpur.common.config import load_config


class ResourceContractTests(unittest.TestCase):
    def test_classifier_round_trip_keeps_dataset_identity(self):
        config = load_config('configs/experiments/rrpd/smoke.yaml')
        classes = ['a', 'b']
        model = MstarClassifier(2, .35, .12)
        payload = classifier_payload(model, classes, config)
        expected = {'manifest_sha256': config['resources']['manifest_sha256'],
                    'dataset_version': config['dataset']['version']}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.pt'; torch.save(payload, path)
            _, info = load_classifier(path, expected_classes=classes, expected_data=expected)
            self.assertEqual(info['dataset_version'], expected['dataset_version'])
            with self.assertRaisesRegex(ValueError, 'manifest differ'):
                load_classifier(path, expected_data={**expected, 'manifest_sha256': 'other'})

    def test_retracted_classifier_is_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'old.pt';path.write_bytes(b'not a checkpoint')
            path.with_suffix('.data_quality_notice.json').write_text(json.dumps({'status':'retracted'}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'retracted'):
                load_classifier(path)

    def test_native_prior_from_old_dataset_is_rejected(self):
        config=load_config('configs/experiments/diffpure/smoke.yaml')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'old.pt'
            torch.save({'format':'advpur_diffusion_v1','profile':'smoke','data_fingerprint':{'manifest_sha256':'old'}},path)
            config['diffusion']['checkpoint']=str(path)
            with self.assertRaisesRegex(ValueError,'another or unrecorded dataset'):
                load_diffusion(config)
