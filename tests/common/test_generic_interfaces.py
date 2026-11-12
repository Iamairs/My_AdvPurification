import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from advpur.common.config import load_config
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.data.factory import Cifar10Dataset
from advpur.common.models.classifier import create_classifier, classifier_payload, load_classifier
from advpur.common.models.classifier import base_classifier_path
from advpur.common.training.diffusion import prepare_images
from advpur.common.models.image_io import restore_model_output
from advpur.methods.diffpure.sde import SDEPurifier
from tests.helpers import make_rgb_folder


class GenericInterfaceTests(unittest.TestCase):
    def config(self, root):
        cfg = load_config('configs/experiments/diffpure/smoke.yaml')
        cfg['dataset'] = {'type': 'imagefolder', 'name': 'fixture_rgb', 'root': str(root), 'version': 'fixture_v1', 'channels': 3, 'image_size': 16}
        cfg['resources'] = {}
        cfg['classifier'] = {'name': 'tiny', 'architecture': 'python', 'factory': 'tests.helpers:tiny_rgb_classifier',
                             'model_kwargs': {'num_classes': 2}, 'in_channels': 3, 'image_size': 16,
                             'normalization': {'mean': [.1, .2, .3], 'std': [.4, .5, .6]}}
        return cfg

    def test_folder_rgb_fingerprint_and_explicit_preprocessing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_rgb_folder(root)
            cfg = self.config(root)
            data = make_dataset(cfg, 'test')
            self.assertEqual(tuple(data[0][0].shape), (3, 16, 16))
            self.assertEqual(data.manifest_sha256, make_dataset(cfg, 'train').manifest_sha256)
            before = dataset_fingerprint(data)
            p = root/data.records[0]['output']
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(p)
            self.assertNotEqual(before['content_sha256'], dataset_fingerprint(make_dataset(cfg, 'test'))['content_sha256'])
            cfg['dataset']['image_size'] = 32
            with self.assertRaisesRegex(ValueError, 'size differs'):
                make_dataset(cfg, 'test')[0]
            cfg['dataset']['resize'] = True
            self.assertEqual(tuple(make_dataset(cfg, 'test')[0][0].shape), (3, 32, 32))

    def test_folder_rejects_content_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_rgb_folder(root)
            (root/'test/class_a/sample.png').write_bytes((root/'train/class_a/sample.png').read_bytes())
            with self.assertRaisesRegex(ValueError, 'across dataset splits'):
                make_dataset(self.config(root), 'train')

    def test_cifar_stratified_val_is_disjoint_and_repeatable(self):
        class FakeCifar:
            base_folder = 'cifar-fixture'
            train_list = [('train.bin', '')]; test_list = [('test.bin', '')]
            classes = ['a', 'b']
            def __init__(self, root, train, download):
                self.targets = [0]*10+[1]*10 if train else [0, 1]
                rng = np.random.default_rng(1 if train else 2)
                self.data = rng.integers(0, 256, (len(self.targets), 32, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp, patch('torchvision.datasets.CIFAR10', FakeCifar):
            root = Path(temp); (root/'cifar-fixture').mkdir()
            for name in ('train.bin', 'test.bin'): (root/'cifar-fixture'/name).write_bytes(name.encode())
            settings = {'root': str(root), 'version': 'fixture', 'channels': 3, 'image_size': 32, 'val_fraction': .2, 'split_seed': 42}
            train, val, test = [Cifar10Dataset(settings, split) for split in ('train', 'val', 'test')]
            ti, vi = [{r['index'] for r in d.records} for d in (train, val)]
            self.assertFalse(ti & vi); self.assertEqual(ti | vi, set(range(20)))
            self.assertEqual((len(train), len(val), len(test)), (16, 4, 2))
            self.assertEqual(val.records, Cifar10Dataset(settings, 'val').records)
            self.assertEqual(len({d.manifest_sha256 for d in (train, val, test)}), 1)
            self.assertEqual(tuple(test[0][0].shape), (3, 32, 32))

    def test_external_classifier_normalizes_once_and_keeps_gradient(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg = self.config(root); settings = cfg['classifier']
            model = create_classifier(settings, ['a', 'b']).eval()
            path = root/'raw.pt'; torch.save({'model': {'module.'+k: v for k, v in model.backbone.state_dict().items()}}, path)
            settings.update(class_names=['a', 'b'], provenance={'source': 'unit fixture', 'dataset_version': 'fixture_v1'}, state_key='model', strip_prefix='module.')
            loaded, _ = load_classifier(path, expected_classes=['a', 'b'], expected_data={'dataset_version': 'fixture_v1'}, settings=settings)
            x = torch.rand(2, 3, 16, 16, requires_grad=True)
            expected = model.backbone((x-torch.tensor([.1, .2, .3]).view(1, 3, 1, 1))/torch.tensor([.4, .5, .6]).view(1, 3, 1, 1))
            torch.testing.assert_close(loaded(x), expected)
            self.assertGreater(float(torch.autograd.grad(loaded(x).square().sum(), x)[0].abs().sum()), 0)
            with self.assertRaisesRegex(ValueError, 'class order'):
                load_classifier(path, expected_classes=['b', 'a'], settings=settings)

    def test_rgb_native_checkpoint_rejects_changed_data_and_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg = self.config(root)
            model = create_classifier(cfg['classifier'], ['a', 'b'])
            fingerprint = {'manifest_sha256': 'abc', 'dataset_version': 'fixture_v1'}
            path = root/'native.pt'
            torch.save(classifier_payload(model, ['a', 'b'], cfg, data_fingerprint=fingerprint), path)
            load_classifier(path, expected_data=fingerprint, settings=cfg['classifier'])
            with self.assertRaisesRegex(ValueError, 'manifest differ'):
                load_classifier(path, expected_data={**fingerprint, 'manifest_sha256': 'changed'})
            changed = copy.deepcopy(cfg['classifier']); changed['normalization']['std'][0] = .9
            with self.assertRaisesRegex(ValueError, 'preprocessing differs'):
                load_classifier(path, settings=changed)

    def test_rgb_preprocessing_does_not_repeat_or_drop_channels(self):
        x = torch.rand(1, 3, 16, 16, requires_grad=True)
        prepared = prepare_images(x, {'in_channels': 3, 'image_size': 16})
        torch.testing.assert_close(prepared, x*2-1)
        restored = restore_model_output(prepared, x.shape, {'gray_output': 'first'})
        self.assertEqual(restored.shape[1], 3)
        self.assertGreater(float(torch.autograd.grad(restored[:, 2].sum(), x)[0][:, 2].abs().sum()), 0)

    def test_rgb_sde_preserves_all_channels_and_exact_input_gradients(self):
        class Epsilon(nn.Module):
            def forward(self, x, t): return torch.cat([x*.1, torch.zeros_like(x)], 1)
        model = {'image_size': 4, 'in_channels': 3, 'learn_sigma': True}
        sampling = {'noise_steps': 2, 'rounds': 1, 'sde': {'gradient': 'adjoint'}}
        purifier = SDEPurifier(Epsilon(), model, sampling)
        x = torch.rand(1, 3, 4, 4, requires_grad=True)
        output = purifier(x, noise=torch.zeros_like(x), brownian_entropy=123)
        self.assertEqual(output.shape, x.shape)
        gradient = torch.autograd.grad(output.sum(), x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient.abs().sum((0, 2, 3)) > 0).all())

    def test_original_score_backend_accepts_rgb_without_grayscale_conversion(self):
        from advpur.methods.factory import make_purifier
        cfg = load_config('configs/experiments/diffpure/smoke_sde_score.yaml')
        cfg['diffusion']['score_sde']['overrides']['data']['num_channels'] = 3
        purifier, _ = make_purifier(cfg, torch.device('cpu'))
        x = torch.rand(1, 3, 32, 32, requires_grad=True)
        output = purifier(x)
        self.assertEqual(output.shape, x.shape)
        gradient = torch.autograd.grad(output.square().mean(), x)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient.abs().sum((0, 2, 3)) > 0).all())

    def test_incompatible_configurations_fail_before_loading_weights(self):
        with self.assertRaisesRegex(ValueError, 'channels differ'):
            load_config('configs/experiments/diffpure/cifar10_sde.yaml', ['classifier.in_channels=1'])
        with self.assertRaisesRegex(ValueError, 'grayscale SAR'):
            load_config('configs/experiments/sar_adp/trans_sar.yaml', overlays=['configs/datasets/cifar10.yaml'])
        with self.assertRaisesRegex(ValueError, 'rounds must be 1'):
            load_config('configs/experiments/diffpure/cifar10_sde.yaml', ['purification.rounds=2'])

    def test_mstar_local_paths_do_not_override_cifar_classifier_selection(self):
        from advpur.common import config as module
        local = module.ROOT/'configs/paths.local.yaml'
        original_read, original_is_file = module._read, Path.is_file
        def read(path, *args):
            if path == local:
                return {'paths': {'base_classifier': 'retired_mstar.pt', 'base_metrics': 'mstar_metrics.json'}}
            return original_read(path, *args)
        def exists(path): return path == local or original_is_file(path)
        with patch.object(module, '_read', side_effect=read), patch.object(Path, 'is_file', exists):
            cfg = load_config('configs/experiments/diffpure/cifar10_sde.yaml')
        self.assertIn('cifar10', base_classifier_path(cfg))
        self.assertEqual(cfg['classifier']['checkpoint'], base_classifier_path(cfg))
        self.assertIsNone(cfg['dataset']['baseline_metrics'])

    def test_shared_classifier_resume_matches_continuous_updates(self):
        from advpur.common.training.classifier import train_classifier
        from advpur.common.artifacts import seed_everything

        class InterruptedAfterCheckpoint(Exception):
            pass

        class MemoryRun:
            id = 'resume'; task = 'train_classifier'

            def __init__(self, path, interrupt=False):
                self.path = path
                self.path.mkdir()
                self.interrupt = interrupt
                self.meta = {'artifacts': {}}

            def record(self, key, value):
                self.meta['artifacts'][key] = value

            def log(self, **kwargs):
                pass

            def checkpoint(self, name, payload):
                torch.save(payload, self.path/(name+'.pt'))
                if self.interrupt and name == 'last':
                    raise InterruptedAfterCheckpoint()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_rgb_folder(root/'images')
            cfg = self.config(root/'images')
            cfg['method'] = 'shared'
            cfg.pop('rrpd', None)
            cfg['classifier_training'].update(epochs=2, batch_size=2, initialize_from_existing=False,
                                              augmentation={'horizontal_flip': True, 'random_crop_padding': 2})
            seed_everything(cfg['seed'])
            train_classifier(cfg, MemoryRun(root/'continuous'), torch.device('cpu'), 'base')
            seed_everything(cfg['seed'])
            with self.assertRaises(InterruptedAfterCheckpoint):
                train_classifier(cfg, MemoryRun(root/'partial', interrupt=True), torch.device('cpu'), 'base')
            resumed = copy.deepcopy(cfg)
            resumed['classifier_training']['resume'] = str(root/'partial/last.pt')
            train_classifier(resumed, MemoryRun(root/'resumed'), torch.device('cpu'), 'base')
            expected = torch.load(root/'continuous/last.pt', weights_only=True)
            actual = torch.load(root/'resumed/last.pt', weights_only=True)
            self.assertEqual(actual['epoch'], 2)
            self.assertEqual(actual['scheduler'], expected['scheduler'])
            self.assertEqual(actual['best_validation_accuracy'], expected['best_validation_accuracy'])
            for name, value in expected['state_dict'].items():
                torch.testing.assert_close(actual['state_dict'][name], value, rtol=0, atol=0)

    def test_shared_rgb_training_diffusion_and_pgd_run_end_to_end(self):
        from advpur.common.training.classifier import train_classifier
        from advpur.common.training.diffusion import train_diffusion
        from advpur.common.evaluation.evaluate import evaluate
        class MemoryRun:
            id = 'integration'; task = 'train_classifier'
            def __init__(self, path):
                self.path = path; path.mkdir()
                for name in ('metrics', 'samples', 'logs'): (path/name).mkdir()
                self.meta = {'source_sha256': 'fixture', 'artifacts': {}}
            def record(self, key, value): self.meta['artifacts'][key] = value
            def log(self, **kwargs): pass
            def checkpoint(self, name, payload):
                directory = self.path/'checkpoints'; directory.mkdir(exist_ok=True)
                torch.save(payload, directory/(name+'.pt'))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_rgb_folder(root/'images')
            cfg = self.config(root/'images')
            cfg['paths'].update(data=str(root/'derived'), checkpoints=str(root/'registry'), outputs=str(root/'outputs'))
            cfg['classifier_training'].update(epochs=1, batch_size=2, initialize_from_existing=False)
            cfg['method'] = 'shared'
            classifier_run = MemoryRun(root/'classifier')
            train_classifier(cfg, classifier_run, torch.device('cpu'), 'base')
            cfg['classifier']['checkpoint'] = str(classifier_run.path/'checkpoints/best.pt')
            cfg['paths']['base_classifier'] = cfg['classifier']['checkpoint']
            cfg['method'] = 'diffpure'; cfg['training']['max_steps'] = 1
            cfg['diffusion']['model']['in_channels'] = 3
            diffusion_run = MemoryRun(root/'prior'); diffusion_run.task = 'train_diffusion'
            train_diffusion(cfg, diffusion_run, torch.device('cpu'))
            cfg['diffusion']['checkpoint'] = str(diffusion_run.path/'checkpoints/best.pt')
            cfg['attacks'][0]['eot'] = 2
            evaluation_run = MemoryRun(root/'evaluate')
            summary = evaluate(cfg, evaluation_run, torch.device('cpu'))
            self.assertEqual(summary['count'], 2)
            images = list(evaluation_run.path.rglob('*__purified.png'))
            self.assertTrue(images)
            with Image.open(images[0]) as image: self.assertEqual(image.mode, 'RGB')
            # The same dataset/classifier contract must also work through released RRPD stages.
            from advpur.methods.rrpd.datasets import build_expert_data
            cfg['method'] = 'rrpd'
            cfg['rrpd'] = load_config('configs/experiments/rrpd/smoke.yaml')['rrpd']
            cfg['rrpd']['training_recipe'] = 'released_staged'
            cfg['rrpd']['training_attack']['steps'] = 1
            cfg['classifier']['base_checkpoint'] = cfg['classifier']['checkpoint']
            offline_run = MemoryRun(root/'offline')
            paths = build_expert_data(cfg, offline_run, torch.device('cpu'))
            cfg['rrpd']['expert_data'] = paths
            cfg['rrpd']['experts']['clean'] = cfg['classifier']['checkpoint']
            for role in ('adversarial', 'purified'):
                run = MemoryRun(root/role)
                train_classifier(cfg, run, torch.device('cpu'), role)
                cfg['rrpd']['experts'][role] = str(run.path/'checkpoints/best.pt')
            result = evaluate(cfg, MemoryRun(root/'rrpd_evaluate'), torch.device('cpu'))
            self.assertEqual(result['count'], 2)
