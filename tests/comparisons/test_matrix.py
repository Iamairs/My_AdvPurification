import unittest
import json
from pathlib import Path
import tempfile
import torch
import yaml

from advpur.comparisons.matrix import expand_matrix, execute_matrix


class MatrixTests(unittest.TestCase):
    def test_axes_expand_and_classifier_overlay_really_changes_model(self):
        spec = {'axes': {'seed': [1, 2], 'purification.noise_steps': [50, 100]}, 'cases': [
            {'name': 'r18', 'config': 'configs/experiments/diffpure/cifar10_sde.yaml'},
            {'name': 'r34', 'config': 'configs/experiments/diffpure/cifar10_sde.yaml', 'overlays': ['configs/classifiers/cifar10_resnet34.yaml']}]}
        jobs = expand_matrix(spec)
        self.assertEqual(len(jobs), 8)
        self.assertEqual({j['config']['classifier']['architecture'] for j in jobs}, {'cifar_resnet18', 'resnet34'})
        self.assertEqual(len({j['id'] for j in jobs}), 8)
        self.assertEqual(len({j['config_sha256'] for j in jobs}), 8)

    def test_invalid_combinations_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, 'channels differ'):
            expand_matrix({'cases': [{'name': 'bad', 'config': 'configs/experiments/diffpure/cifar10_sde.yaml',
                                     'overlays': ['configs/classifiers/mstar_resnet18.yaml']}]})

    def test_execute_tracks_real_cli_runs_in_separate_namespaces(self):
        from advpur.common.config import load_config
        from advpur.common.data import make_dataset, dataset_fingerprint
        from advpur.common.models.classifier import create_classifier, classifier_payload
        from tests.helpers import make_rgb_folder
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); make_rgb_folder(root/'images')
            cfg = load_config('configs/experiments/diffpure/smoke.yaml')
            cfg.update(method='shared', device='cpu', attacks=[])
            cfg['dataset'] = {'type': 'imagefolder', 'name': 'fixture_rgb', 'root': str(root/'images'), 'version': 'fixture', 'channels': 3, 'image_size': 16, 'baseline_metrics': None}
            cfg['resources'] = {}
            cfg['classifier'] = {'name': 'tiny', 'architecture': 'python', 'factory': 'tests.helpers:tiny_rgb_classifier',
                                 'in_channels': 3, 'image_size': 16, 'normalization': {'mean': [0., 0., 0.], 'std': [1., 1., 1.]}, 'checkpoint': str(root/'classifier.pt')}
            cfg['evaluation']['save_samples'] = 0
            data = make_dataset(cfg, 'train')
            model = create_classifier(cfg['classifier'], data.classes)
            torch.save(classifier_payload(model, data.classes, cfg, data_fingerprint=dataset_fingerprint(data)), root/'classifier.pt')
            experiment = root/'experiment.yaml'; experiment.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            spec = {'name': 'cli_test', 'output_root': str(root/'outputs'), 'axes': {'seed': [11, 12]},
                    'set': {'paths.outputs': str(root/'outputs')}, 'cases': [{'name': 'baseline', 'config': str(experiment)}]}
            matrix = root/'matrix.yaml'; matrix.write_text(yaml.safe_dump(spec), encoding='utf-8')
            result = execute_matrix(matrix)
            record = json.loads((result/'matrix.json').read_text(encoding='utf-8'))
            self.assertEqual(record['status'], 'completed')
            self.assertEqual(len(record['jobs']), 2)
            for job in record['jobs']:
                path = Path(job['run_dir'])
                self.assertTrue((path/'metrics/summary.json').is_file())
                self.assertEqual(path.parts[-6:-2], ('shared', 'fixture_rgb', 'tiny', 'evaluate'))
