import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from advpur.common.config import load_config
from advpur.methods.diffpure.sde import SDEPurifier
from advpur.research.sar_structure.clean_reference import (
    BoundedResidual, cached_references, direction_metrics, endpoint, local_loss, local_maps,
    local_targets, make_corrected, references, rms, select_points,
)
from advpur.research.sar_structure.reference_evaluation import (
    _evaluate_batch, comparisons, gradient_directions, review, summarize,
)
from advpur.research.sar_structure.reference_study import (
    DEFAULT_CONFIG, match_strength, run_evaluation, train_control, validate_settings, validation_indices,
)


class TinyScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficient = nn.Parameter(torch.tensor(.1))

    def forward(self, image, timestep, **kwargs):
        return torch.cat((image * self.coefficient, torch.zeros_like(image)), dim=1)


def base_fixture(noise_steps=20):
    return SDEPurifier(TinyScore(), {'in_channels': 1, 'image_size': 12, 'learn_sigma': True},
                       {'noise_steps': noise_steps, 'resize_to_model': False, 'sde': {'gradient': 'direct'}})


def settings_fixture():
    cfg = load_config(DEFAULT_CONFIG)['research_clean_reference']
    return {**cfg, 'interval': [8, 0], 'roi_size': 8, 'width': 4}


class FixedCleanReferenceTest(unittest.TestCase):
    def test_config_isolated(self):
        cfg = load_config(DEFAULT_CONFIG)
        settings = validate_settings(cfg)
        self.assertEqual(settings['interval'], [16, 0])
        self.assertEqual(settings['max_steps'], 2000)
        self.assertEqual(settings['smoke_steps'], 20)

    def test_zero_correction_has_finite_gradient_and_cap_is_per_sample(self):
        branch = BoundedResidual(width=4, kappa=.5)
        state = torch.rand(2, 1, 12, 12)
        epsilon = torch.stack((torch.full_like(state[0], .2), torch.full_like(state[0], .8)))
        time = torch.tensor([.012, .012])
        branch(state, epsilon, time).mean().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in branch.parameters()))
        self.assertGreater(float(branch.net[-1].bias.grad.abs()), 0.)
        self.assertLess(float(branch.net[-1].bias.grad.abs()), 10.,
                        'Zero initialization must not amplify the first gradient by the cap floor')
        with torch.no_grad():
            branch.net[-1].bias.fill_(10)
            values = branch(state, epsilon, time)
            torch.testing.assert_close(rms(values), rms(epsilon) * .5)
            torch.testing.assert_close(branch(state, epsilon * 0, time), torch.zeros_like(state))

    def test_reference_cache_replays_endpoints_and_rejects_corruption(self):
        base = base_fixture()
        clean = torch.rand(2, 1, 12, 12)
        with tempfile.TemporaryDirectory() as folder:
            old = cached_references(folder, {'ids': ['x', 'y']}, base, clean, clean, (8, 0), 42)
            read = cached_references(folder, {'ids': ['x', 'y']}, base, clean, clean, (8, 0), 42)
            self.assertEqual(read.start, 0)
            self.assertEqual(len(read.targets), 2)
            torch.testing.assert_close(old.targets[0], old.targets[1], atol=0, rtol=0)
            torch.testing.assert_close(old.drive.increments, read.drive.increments, atol=0, rtol=0)
            output = endpoint(base, read.prefixes[0], read.drive, read.start, clean.shape)
            torch.testing.assert_close(output, old.targets[0], atol=0, rtol=0)
            path = next(Path(folder).glob('*.pt'))
            saved = torch.load(path, weights_only=True)
            saved['tensors']['clean_ref'].add_(1)
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, 'cache content'):
                cached_references(folder, {'ids': ['x', 'y']}, base, clean, clean, (8, 0), 42)

    def test_local_signed_maps_and_reference_filter(self):
        config = settings_fixture()
        clean = torch.zeros(1, 1, 12, 12)
        clean[..., 6, 6] = 1
        contrast, gradient = local_maps(clean)
        self.assertEqual(float(contrast[0, 0, 4, 4]), 1.)
        self.assertEqual(float(gradient[0, 0, 4, 4]), -1.)
        self.assertLess(float(local_maps(torch.ones_like(clean))[0].abs().max()), 1e-6)
        trusted = local_targets(clean, clean.clone(), config)
        rejected = local_targets(clean, torch.zeros_like(clean), config)
        self.assertTrue(any(len(p[0]) for p in trusted[1]))
        self.assertTrue(all(not len(p[0]) for p in rejected[1]))
        output = (clean * .5).requires_grad_()
        loss = local_loss((output, clean), trusted)
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertGreater(float(output.grad.abs().sum()), 0.)
        self.assertEqual(float(local_loss((output, clean), rejected)), 0.)
        points = select_points(torch.ones(8, 8).numpy(), (2, 10, 2, 10), 2, 3)
        self.assertEqual(points, [0, 4])

    def test_shape_and_sign_of_independent_metrics(self):
        image = torch.zeros(2, 1, 12, 12)
        image[..., 4:8, 5:9] = 1.
        cosine = gradient_directions(image, image, (2, 10, 2, 10))
        torch.testing.assert_close(cosine, torch.ones_like(cosine))
        torch.testing.assert_close(gradient_directions(image * 0, image, (2, 10, 2, 10)), cosine * 0)
        torch.testing.assert_close(gradient_directions(-image, image, (2, 10, 2, 10)), -cosine)
        actual = direction_metrics(image, image + .1, image)
        torch.testing.assert_close(actual[:, 0], torch.ones(2))
        torch.testing.assert_close(actual[:, 1], torch.zeros(2))
        self.assertTrue(torch.isnan(direction_metrics(image, image, image)).all())

    def test_small_training_resumes_and_evaluates_all_controls(self):
        class Data:
            def __len__(self):
                return 4

        class Classifier(nn.Module):
            def forward(self, values):
                means = values.flatten(1).mean(1)
                return torch.stack((means, 1 - means), dim=1)

        class Pairs:
            def __getitem__(self, i):
                noise = torch.Generator().manual_seed(i)
                clean = torch.rand(1, 12, 12, generator=noise) * .9 + .05
                return clean, clean + .01, i % 2, f'train/class{i % 2}/{i}.png'

        settings = {**settings_fixture(), 'calibration_batches': 2, 'max_steps': 2, 'save_every': 1, 'save_at': [1]}
        config = {'research_clean_reference': settings}
        base = base_fixture()
        models = {'a0': (base, None)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for group in ('a1', 'a2', 'a3'):
                result = train_control(config, root, group, base, Data(), Pairs(), 'tiny', torch.device('cpu'))
                resumed = train_control(config, root, group, base, Data(), Pairs(), 'tiny', torch.device('cpu'))
                self.assertEqual(resumed, result)
                self.assertEqual(result['steps'], 2)
                model, branch = make_corrected(base, settings)
                saved = torch.load(root / 'training' / group / 'last.pt', weights_only=True)
                branch.load_state_dict(saved['branch'])
                models[group] = model, branch
            clean = torch.stack([Pairs()[0][0], Pairs()[1][0]])
            evaluated = _evaluate_batch(base, models, {'clean': clean, 'pgd': clean + .01},
                                        torch.tensor([0, 1]), ['a', 'b'], Classifier(),
                                        (2, 10, 2, 10), None, settings, 42, True)
            self.assertEqual(set(evaluated['rows']), set(models))
            for group, rows in evaluated['rows'].items():
                metrics = summarize(rows, ('clean', 'pgd'))
                self.assertEqual(metrics['count'], 2)
                self.assertEqual(metrics['pgd']['r3']['count'], 0)
                if group != 'a0':
                    self.assertEqual(len(evaluated['traces'][group]['pgd']), 8)
            truth = references(base, clean, clean, (8, 0), 42)
            with torch.no_grad():
                torch.testing.assert_close(base(clean, noise=truth.drive.noise, brownian_entropy=42),
                                           truth.targets[0], atol=1e-6, rtol=0)

    def test_comparisons_preserve_seed_pairing_and_gate_requires_consistent_gain(self):
        def group_metrics(correct):
            rows = [{'sample_id': str(i), 'clean_correct': 1, 'pgd_correct': int(i < correct),
                     'joint_correct': int(i < correct), 'pgd_sobel': correct / 3, 'pgd_r3': None}
                    for i in range(3)]
            return {'rows': rows, 'metrics': {'count': 3, 'clean': {'correct': 3}, 'pgd': {'correct': correct}}}

        reports = {seed: {group: group_metrics(value) for group, value in
                          zip(('a0', 'a1', 'a2', 'a3'), (1, 1, 2, 3 if seed == 1 else 1))}
                   for seed in (1, 2)}
        self.assertEqual(review(reports, [1, 2], .01)['selected'], 'a2')
        stats = comparisons(reports, [('a2', 'a0')], ('clean', 'pgd'), [1, 2], repetitions=20)
        self.assertEqual(stats[1]['all_seed_paired_count'], 3)
        self.assertAlmostEqual(stats[1]['delta_mean'], 1 / 3)
        self.assertIsNone(stats[-1]['sample_paired_bootstrap95'])


    def test_archived_split_reproduces_sample_ids(self):
        from advpur.common.config import resolve_path
        from advpur.research.sar_structure.paired_study import read
        settings = load_config(DEFAULT_CONFIG)['research_clean_reference']
        original = read(resolve_path(settings['validation_split']))
        records = [{} for _ in range(413)]
        for section, indices in original['indices'].items():
            for idx, sid in zip(indices, original['ids'][section]):
                records[idx] = {'output': sid, 'class': sid.split('/')[1]}
        data = type('Data', (), {'classes': sorted({r['class'] for r in records}), 'records': records,
                                 '__len__': lambda _: len(records)})()
        indices, ids = validation_indices(data, settings)
        self.assertEqual(indices, original['indices'])
        self.assertEqual(ids, original['ids'])

    def test_evaluation_journal_resumes_and_rejects_changed_identity(self):
        from advpur.research.sar_structure.reference_evaluation import evaluate
        base = base_fixture()
        cfg = {'research_clean_reference': {**settings_fixture(), 'eval_batch_size': 2}}

        class Data:
            records = [{'output': 'val/a/1.png'}, {'output': 'val/b/2.png'}]

        class Scores(nn.Module):
            def forward(self, image):
                value = image.flatten(1).mean(1)
                return torch.stack((value, 1 - value), dim=1)

        clean = torch.rand(2, 1, 12, 12)
        ids = [row['output'] for row in Data.records]
        with tempfile.TemporaryDirectory() as directory, \
                patch('advpur.research.sar_structure.reference_evaluation.load_pairs', return_value=(Data(), object())), \
                patch('advpur.research.sar_structure.reference_evaluation.classifier', return_value=(Scores(), {'sha256': 'dummy'})), \
                patch('advpur.research.sar_structure.reference_evaluation.dataset_fingerprint', return_value={'split': 'val'}), \
                patch('advpur.research.sar_structure.reference_evaluation.batch',
                      return_value=(clean, (clean + .01).clamp(max=1), torch.tensor([0, 1]), ids)) as sample:
            root = Path(directory)
            args = (cfg, root, torch.device('cpu'), base, {'a0': (base, None)})
            first = evaluate(*args, {'run': 'original'}, 'diagnostic', 42, [0, 1])
            second = evaluate(*args, {'run': 'original'}, 'diagnostic', 42, [0, 1])
            self.assertEqual(sample.call_count, 1)
            self.assertEqual(first, second)
            self.assertTrue((root / 'evaluation/diagnostic/42/examples.pt').is_file())
            with self.assertRaisesRegex(ValueError, 'Evaluation settings changed'):
                evaluate(*args, {'run': 'changed'}, 'diagnostic', 42, [0, 1])

    def test_formal_evaluation_requires_confirmation_lock(self):
        cfg = {'research_clean_reference': settings_fixture()}
        with tempfile.TemporaryDirectory() as directory, \
                patch('advpur.research.sar_structure.reference_study.load_controls') as load:
            with self.assertRaisesRegex(ValueError, 'passed diagnostic and confirmation'):
                run_evaluation(cfg, Path(directory), torch.device('cpu'), None, 'test', {}, 'test')
            load.assert_not_called()

    def test_strength_one_reuses_a1_baseline(self):
        def by_group(value):
            return {'metrics': {case: {'rms_change_median': value} for case in ('clean', 'pgd')}}
        reports = {1: {'a1': by_group(.1), 'a1_strength_0.5': by_group(.05), 'a2': by_group(.102), 'a3': by_group(.05)}}
        match = match_strength(reports, (.5, 1.), .1)
        self.assertEqual(match['a2']['matched'], 'a1')
        self.assertEqual(match['a3']['matched'], 'a1_strength_0.5')
