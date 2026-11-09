from pathlib import Path
import os
import tempfile
import unittest

from advpur.common.config import ROOT, load_config


class ConfigTests(unittest.TestCase):
    def test_paths_independent_of_working_directory(self):
        original=Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                config=load_config("configs/experiments/diffpure/smoke.yaml")
            finally:os.chdir(original)
        self.assertEqual(config['method'],'diffpure')
        self.assertNotIn('${',str(config))

    def test_override_and_formal_untrained_guard(self):
        config=load_config('configs/experiments/diffpure/smoke.yaml',['training.max_steps=3'])
        self.assertEqual(config['training']['max_steps'],3)
        with self.assertRaises(ValueError):load_config('configs/experiments/diffpure/smoke.yaml',['profile=benchmark'])

    def test_all_method_profiles_parse(self):
        for method in ['diffpure','rrpd','sar_adp']:
            for profile in ['smoke','paper','benchmark']:
                config=load_config(f'configs/experiments/{method}/{profile}.yaml')
                self.assertEqual(config['method'],method)
                self.assertEqual(config['profile'],profile)
