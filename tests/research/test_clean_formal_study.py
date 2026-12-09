import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from advpur.common.artifacts import atomic_json, file_hash
from advpur.research.sar_structure.clean_formal_study import final_rows, review, GROUPS, SEEDS
from advpur.research.sar_structure.clean_formal_evaluation import aggregate, paired_comparison
from advpur.research.sar_structure.clean_formal_publish import publish_results, publication_paths


class CleanFormalStudyTests(unittest.TestCase):
    def write_diagnostic(self, root, model, seed, clean, pgd):
        folder = root / model
        folder.mkdir(exist_ok=True)
        path = folder / f'diagnostic_{seed}.csv'
        rows = []
        for i, (c, a) in enumerate(zip(clean, pgd)):
            for case, correct in [('clean', c), ('pgd10', a)]:
                rows.append({'sample_id': str(i), 'case': case, 'stage': 120,
                             'original_correct': int(i != 2), 'correct': correct, 'mse_clean': .1})
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        atomic_json(path.with_suffix('.json'), {'status': 'completed', 'count': len(clean),
                                               'csv_sha256': file_hash(path)})
        return path

    def test_screen_gate_uses_clean_flips_and_rejects_attack_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in SEEDS:
                for model in GROUPS:
                    self.write_diagnostic(root, model, seed,
                                          [0, 1, 1] if model != 'd1' else [1, 1, 0], [1, 1, 0])
            # d1 loses a rescue of the originally wrong sample, but fixes a clean flip.
            result = review(root, 'diagnostic')
            self.assertEqual(result['supported_candidates'], ['d1'])
            self.assertEqual(result['comparisons'][0]['candidate_metrics']['original_correct'], 2)
            self.write_diagnostic(root, 'd1', SEEDS[1], [1, 1, 0], [0, 1, 0])
            self.assertEqual(review(root, 'diagnostic')['supported_candidates'], [])

    def test_diagnostic_hash_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self.write_diagnostic(root, 'd0', SEEDS[0], [1, 0], [0, 1])
            path.write_text(path.read_text(encoding='utf-8-sig').replace('1,clean', '0,clean'), encoding='utf-8-sig')
            with self.assertRaises(ValueError):
                final_rows(root, 'diagnostic', 'd0', SEEDS[0])
            report = {'status': 'completed', 'count': 2, 'csv_sha256': file_hash(path)}
            atomic_json(path.with_suffix('.json'), report)
            with self.assertRaises(ValueError):
                final_rows(root, 'diagnostic', 'd0', SEEDS[0])

    def test_bootstrap_retains_same_sample_across_seeds(self):
        left = {SEEDS[0]: {'a': {'clean_correct': 1}, 'b': {'clean_correct': 0}},
                SEEDS[1]: {'a': {'clean_correct': 0}, 'b': {'clean_correct': 1}}}
        right = {SEEDS[0]: {'a': {'clean_correct': 0}, 'b': {'clean_correct': 1}},
                 SEEDS[1]: {'a': {'clean_correct': 1}, 'b': {'clean_correct': 0}}}
        paired = paired_comparison(left, right, 'clean', repetitions=50)
        self.assertEqual(paired['sample_paired_bootstrap95'], [0, 0])
        self.assertEqual(paired['per_seed'][0]['gains'], 1)
        self.assertEqual(paired['per_seed'][0]['losses'], 1)

    def test_metrics_separate_original_correct_denominator_and_rescues(self):
        rows = []
        for sid, original, clean in [('a', 1, 0), ('b', 0, 1), ('c', 1, 1)]:
            row = {'sample_id': sid, 'original_correct': original, 'joint_correct': clean}
            for case in ('clean', 'pgd', 'aa'):
                row[case + '_correct'] = clean
                row[case + '_mse'] = .01
            rows.append(row)
        result = aggregate(rows)
        self.assertEqual((result['count'], result['original_correct'], result['clean_flips'], result['clean_rescues']),
                         (3, 2, 1, 1))
        with self.assertRaises(ValueError):
            aggregate(rows + rows[:1])

    def test_publication_cannot_run_on_incomplete_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic_json(root / 'formal_state.json', {'jobs': {}})
            with mock.patch('advpur.research.sar_structure.clean_formal_publish.git') as git:
                with self.assertRaises(ValueError):
                    publish_results(root)
                git.assert_not_called()
        self.assertFalse(any(p.startswith('outputs/') or p.endswith('.pt') for p in publication_paths()))


if __name__ == '__main__':
    unittest.main()
