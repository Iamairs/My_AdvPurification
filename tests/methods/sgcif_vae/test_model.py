from pathlib import Path
import unittest

import torch

from advpur.common.config import ROOT, load_config
from advpur.methods.sgcif_vae.consistency import check_consistency
from advpur.methods.sgcif_vae.model import OFFICIAL_CLASSES, build_model, output_order
from advpur.methods.sgcif_vae.losses import Objective
from advpur.methods.sgcif_vae.source import SOURCE, provenance


@unittest.skipUnless((SOURCE/'training/model/sgcif/sg.py').is_file(), 'Restore pinned SGCIF-VAE sources first')
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_outputs_at_tr_losses_and_gradients(self):
        result = check_consistency(d=8, z=16)
        self.assertTrue(result['passed'])
        self.assertEqual(result['input_gradient_max_abs_difference'], 0.)
        self.assertGreater(result['batch1_vs_batch2_max_abs_difference_random_model'], 0.)

    def test_class_mapping_accounts_for_btr60_btr70(self):
        classes = ['2S1', 'BMP2', 'BRDM2', 'BTR60', 'BTR70', 'D7', 'T62', 'T72', 'ZIL131', 'ZSU234']
        self.assertEqual(output_order(OFFICIAL_CLASSES, classes), [0,1,2,4,3,5,6,7,8,9])
        with self.assertRaises(ValueError):
            output_order(OFFICIAL_CLASSES, classes[:-1]+['unknown'])

    def test_paper_objective_keeps_distinct_latent_and_weighting(self):
        torch.manual_seed(5)
        net = build_model({'d': 8, 'z': 16}, OFFICIAL_CLASSES).train()
        x = torch.rand(3, 1, 128, 128)
        obj = Objective(dict(objective='paper_objective', variant='at', alpha=.1, beta=1., lam=.1), 16)
        loss, _ = obj(net, x, x, torch.tensor([0,1,2]))
        grad = torch.autograd.grad(loss, net.fc21.weight)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertAlmostEqual(float(loss), obj.last['classification']+.1*obj.last['kl']+obj.last['bdib'], places=4)
        self.assertFalse(net.fc21._forward_pre_hooks)  # hooks cannot leak across calls

    def test_configs_and_batch1_overlay_preserve_training64(self):
        for file in (ROOT/'configs/sgcif_vae').glob('*.yaml'):
            if file.stem not in {'eval_batch1', 'matrix_train', 'released_eval', 'eval_clean', 'eval_pgd8'}:
                cfg = load_config(file)
                self.assertEqual(cfg['method'], 'sgcif_vae')
        cfg = load_config('configs/sgcif_vae/mstar_tr.yaml', overlays=['configs/sgcif_vae/eval_batch1.yaml'])
        self.assertEqual(cfg['evaluation']['batch_size'], 1)
        self.assertEqual(cfg['sgcif_training']['batch_size'], 64)
        for expression in ('dataset.channels=3', 'sgcif_vae.model.d=8', 'sgcif_training.batch_size=1'):
            with self.assertRaises(ValueError):
                load_config('configs/sgcif_vae/mstar_at.yaml', [expression])

    def test_source_fingerprint_is_pinned(self):
        self.assertEqual(provenance()['commit'], '11125c64f9183fceac7ed51ecb577d4896cd53b1')
        self.assertEqual(len(provenance()['text_sha256']), 7)
