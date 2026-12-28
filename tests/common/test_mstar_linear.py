"""Version isolation and model contracts without requiring the external image archive."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from advpur.common import config
from advpur.common.config import load_config, version_local_paths
from advpur.common.models.classifier import build_backbone, classifier_spec, load_classifier
from scripts.common.configure_resources import install_config


BASE = 'configs/common/verify_existing.yaml'
LINEAR = '034cf965aac1d4fc45b21fc4c1e77961ba59d47664b94a53298a36fc6fc07e7e'
SQRT = '3c1dd57b0a8c029194dbfc7e1ec01007ec9450b0ba0b1986a81ede8d7c0eeb5c'


class DatasetBindingTests(unittest.TestCase):
    def test_default_and_historical_configs(self):
        for path in (BASE, 'configs/experiments/diffpure/mstar_linear_train.yaml',
                     'configs/experiments/shared/linf8.yaml'):
            cfg = load_config(path)
            self.assertEqual(cfg['dataset']['name'], 'mstar_soc_linear_v1')
            self.assertEqual(cfg['resources']['manifest_sha256'], LINEAR)
            self.assertIsNone(cfg['dataset']['baseline_metrics'])
            self.assertEqual(cfg['classifier']['checkpoint'], cfg['paths']['classifier_linear'])
        for item, digest in [('diffpure/mstar_native_sde_train', 'a5b5254a'),
                             ('diffpure/mstar_native_sde_eval', '5a563920'),
                             ('research/sar_structure/mstar_clean_preservation', '5a563920'),
                             ('sgid/mstar_paired', '5a563920'), ('dilca/mstar_paired', '5a563920'),
                             ('rrpd/released_staged', 'a5b5254a'), ('shared/sgcif_reference', 'a5b5254a'),
                             ('sar_adp/trans_sar', 'a5b5254a')]:
            with self.subTest(item):
                cfg = load_config(f'configs/experiments/{item}.yaml')
                self.assertEqual(cfg['resources']['manifest_sha256'], SQRT)
                self.assertTrue(cfg['resources']['classifier_sha256'].startswith(digest))
                key = 'classifier_v3_aug' if digest == '5a563920' else 'classifier_v3'
                self.assertEqual(cfg['classifier']['checkpoint'], cfg['paths'][key])

    def test_legacy_machine_paths_do_not_override_linear_bundle(self):
        local = config.ROOT/'configs/paths.local.yaml'
        original, exists = config._read, Path.is_file
        old = {'paths': {'mstar': 'sqrt', 'base_classifier': 'old.pt', 'base_metrics': 'old.json'}}
        def read(path, *args):
            return old if path == local else original(path, *args)
        with patch.object(config, '_read', side_effect=read), patch.object(Path, 'is_file', lambda p: p == local or exists(p)):
            linear = load_config(BASE)
            legacy = load_config(BASE, overlays=['configs/common/mstar_v3.yaml'])
        self.assertTrue(linear['dataset']['root'].endswith('MSTAR_Linear_Bundle/data/mstar_soc'))
        self.assertTrue(linear['classifier']['checkpoint'].endswith('mstar_linear/weights/resnet18.pt'))
        self.assertEqual(legacy['dataset']['root'], 'sqrt')
        self.assertEqual(legacy['classifier']['checkpoint'], 'old.pt')
        self.assertEqual(legacy['dataset']['baseline_metrics'], 'old.json')
        self.assertEqual(version_local_paths({'paths': {'mstar': 'a', 'mstar_v3': 'b'}}), {'paths': {'mstar_v3': 'b'}})

    def test_portable_bundle_updates_only_its_version(self):
        paths = {'classifier_v3_aug': 'aug.pt', 'mstar_v3': 'legacy', 'outputs': 'lab'}
        cfg = load_config(BASE)
        manifest = {**cfg['resources'], 'dataset_version': cfg['dataset']['version']}
        def digest(path):
            return manifest['classifier_sha256'] if path.suffix == '.pt' else manifest['manifest_sha256']
        with patch('scripts.common.configure_resources.file_hash', side_effect=digest):
            installed = install_config(Path('bundle'), manifest, {'paths': paths})
            self.assertEqual(installed['paths'], {**paths, 'mstar_linear': str(Path('bundle/mstar')),
                                                   'classifier_linear': str(Path('bundle/classifier.pt'))})
            with self.assertRaisesRegex(ValueError, 'pinned'):
                install_config(Path('bundle'), {**manifest, 'manifest_sha256': SQRT}, {})


class LinearReaderTests(unittest.TestCase):
    def test_native_reader_overlays_and_output_shapes(self):
        seen = set()
        for name in ['resnet18', 'vgg19', 'mobilenet_v1', 'vit_tiny_patch16']:
            cfg = load_config(BASE, overlays=[f'configs/classifiers/mstar_linear_{name}.yaml'])
            s = cfg['classifier']
            self.assertEqual(s['name'], name)
            self.assertEqual(s['checkpoint'], s['base_checkpoint'])
            self.assertEqual(s['sha256'], cfg['resources']['classifier_sha256'])
            seen.add(s['sha256'])
            spec = classifier_spec({'architecture': s['architecture']})
            self.assertEqual(spec['in_channels'], 1)
            # No VGG parameter allocation or external weights needed for shape checks.
            with torch.device('cpu' if name == 'vit_tiny_patch16' else 'meta'):
                model = build_backbone(spec, 10).eval()
                self.assertEqual(model(torch.empty(2, 1, 128, 128)).shape, (2, 10))
        self.assertEqual(len(seen), 4)

    def test_incompatible_mstar_settings_rejected(self):
        for extra in [{'in_channels': 3}, {'image_size': 64}, {'model_kwargs': {'width': 2}}]:
            with self.assertRaises(ValueError):
                build_backbone({'architecture': 'mobilenet_v1_gray_mstar', **extra}, 10)

    def test_bundle_style_checkpoint_is_strict_and_normalizes_once(self):
        arch = 'mobilenet_v1_gray_mstar'
        backbone = build_backbone({'architecture': arch}, 2).eval()
        state = dict(architecture=arch, dataset_version='linear', dataset_manifest_sha256=LINEAR,
                     class_names=['a', 'b'], class_to_index={'a': 0, 'b': 1}, image_size=128,
                     normalization_mean=.15, normalization_std=.12, state_dict=backbone.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(state, path)
            reader, _ = load_classifier(path, expected_data={'manifest_sha256': LINEAR})
            x = torch.rand(2, 1, 128, 128)
            torch.testing.assert_close(reader(x), backbone((x-.15)/.12), rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'manifest differ'):
                load_classifier(path, expected_data={'manifest_sha256': SQRT})
            with self.assertRaisesRegex(ValueError, 'version differs'):
                load_classifier(path, expected_data={'dataset_version': 'v3'})
            with self.assertRaisesRegex(ValueError, 'architecture differs'):
                load_classifier(path, settings={'architecture': 'vit_tiny_patch16_gray_mstar'})
            with self.assertRaisesRegex(ValueError, 'class order'):
                load_classifier(path, expected_classes=['b', 'a'])
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                load_classifier(path, settings={'sha256': 'wrong'})
