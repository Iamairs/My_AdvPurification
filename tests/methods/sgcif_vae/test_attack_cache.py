import unittest
from pathlib import Path
import tempfile
import json

import torch
from torch import nn
from torch.nn import functional as F

from advpur.methods.sgcif_vae.attack_cache import EncodedCohort, DeterministicVJPCache, _frozen_eval
from advpur.methods.sgcif_vae.attacks import FixedCompanions
from advpur.methods.sgcif_vae.model import SGCIFVAE, build_model, OFFICIAL_CLASSES
from advpur.methods.sgcif_vae.source import SOURCE


class Smooth(nn.Module):
    def forward(self, x):
        z = x.flatten(1).sin().mean(1)
        return torch.stack([z, z.square(), -z], 1)


class VJPCacheTests(unittest.TestCase):
    def test_identical_eot_keeps_values_and_derivatives_without_twenty_network_calls(self):
        model = Smooth().eval().requires_grad_(False)
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        x = torch.rand(1,1,4,4).requires_grad_()
        reference = torch.autograd.grad(F.cross_entropy(model(x), torch.tensor([1])), x)[0]
        for _ in range(20):
            logits = cache(x)
            gradient = torch.autograd.grad(F.cross_entropy(logits, torch.tensor([1])), x)[0]
            torch.testing.assert_close(gradient, reference, rtol=0, atol=0)
        self.assertEqual(cache.network_forwards, 1)
        self.assertEqual(cache.network_backwards, 1)
        self.assertEqual(cache.vjp_hits, 19)

    def test_changed_loss_vector_recomputes_the_correct_vjp(self):
        model = Smooth().eval()
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        x = torch.rand(1,1,4,4).requires_grad_()
        for label in (0, 1, 2):
            a = torch.autograd.grad(F.cross_entropy(cache(x), torch.tensor([label])), x)[0]
            b = torch.autograd.grad(F.cross_entropy(model(x), torch.tensor([label])), x)[0]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(cache.network_backwards, 3)

    def test_no_grad_then_grad_and_multiple_live_forward_contexts(self):
        model = Smooth().eval()
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        x = torch.rand(1,1,4,4).requires_grad_()
        y = torch.rand(1,1,4,4).requires_grad_()
        with torch.no_grad():
            torch.testing.assert_close(cache(x), model(x))
        a, b = cache(x), cache(y)
        ga, gb = torch.autograd.grad(a.sum()+2*b.sum(), (x,y))
        ra, rb = torch.autograd.grad(model(x).sum()+2*model(y).sum(), (x,y))
        torch.testing.assert_close(ga, ra)
        torch.testing.assert_close(gb, rb)

    def test_gradient_and_inference_kernel_values_are_never_cross_reused(self):
        class ModeSensitive(Smooth):
            def forward(self, x):
                output = super().forward(x)
                if torch.is_grad_enabled() and x.requires_grad:
                    output = output + output.new_tensor([.003, -.002, .001])
                return output
        model = ModeSensitive().eval().requires_grad_(False)
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        x = torch.rand(1,1,4,4).requires_grad_()
        label = torch.tensor([1])
        for _ in range(2):
            with torch.no_grad():
                torch.testing.assert_close(cache(x), model(x), rtol=0, atol=0)
            expected = model(x)
            gradient = torch.autograd.grad(F.cross_entropy(expected,label),x)[0]
            for _ in range(3):
                actual = cache(x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(F.cross_entropy(actual,label),x)[0],
                                           gradient, rtol=0, atol=0)
        self.assertEqual(cache.vjp_hits, 4)

    def test_training_and_higher_order_use_rejected(self):
        model = Smooth().train()
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        with self.assertRaisesRegex(ValueError, 'eval-only'):
            cache(torch.rand(1,1,4,4))
        model.eval()
        with self.assertRaisesRegex(ValueError, 'first-order'):
            x = torch.rand(1,1,4,4).requires_grad_()
            torch.autograd.grad(cache(x).sum(), x, create_graph=True)

    def test_official_aa_cached_and_uncached_agree_with_same_seed_and_budget(self):
        from advpur.common.attacks.autoattack import autoattack
        class Decision(nn.Module):
            def forward(self, x):
                z = x.flatten(1).mean(1)-.5
                return torch.stack([20*z,-20*z,torch.full_like(z,-5)],1)
        model = Decision().eval().requires_grad_(False)
        cache = DeterministicVJPCache(model, lambda: _frozen_eval(model))
        x,y = torch.full((1,1,4,4),.51),torch.tensor([0])
        cfg = dict(norm='linf',epsilon=.1,version='rand',iterations=4,eot=20,restarts=1)
        with tempfile.TemporaryDirectory() as directory:
            a,_ = autoattack(model,x,y,cfg,profile='smoke',seed=17,log_path=Path(directory)/'original.log')
            b,_ = autoattack(cache,x,y,cfg,profile='smoke',seed=17,log_path=Path(directory)/'cached.log')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertGreater(cache.vjp_hits, 0)


@unittest.skipUnless((SOURCE/'training/model/sgcif/sg.py').is_file(), 'Restore pinned source first')
class EncodedCohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_original_cohort_values_and_input_gradient_with_changed_candidates(self):
        torch.manual_seed(7)
        net = build_model({'d':8,'z':16}, OFFICIAL_CLASSES)
        system = SGCIFVAE(net, list(range(10))).eval().requires_grad_(False)
        cohort = torch.rand(3,1,128,128)
        prepared = EncodedCohort(system, cohort)
        for index in (0,2):
            candidate = (cohort[index:index+1]+.01).clamp(0,1).requires_grad_()
            reference = FixedCompanions(system, cohort, index)(candidate)
            actual = prepared.target(index)(candidate)
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-6)
            a = torch.autograd.grad(actual.sum(), candidate)[0]
            b = torch.autograd.grad(reference.sum(), candidate)[0]
            torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-5)
        with torch.no_grad():
            system.net.fc21.bias.add_(.1)
        with self.assertRaisesRegex(ValueError, 'changed'):
            prepared.target(0)(cohort[:1])

    def test_encoder_batch_dependence_cannot_be_silently_ignored(self):
        net = build_model({'d':8,'z':16}, OFFICIAL_CLASSES)
        system = SGCIFVAE(net,list(range(10))).eval().requires_grad_(False)
        system.net.bnlayer.bn.track_running_stats = False
        with self.assertRaisesRegex(ValueError, 'batch-dependent'):
            EncodedCohort(system, torch.rand(2,1,128,128))

    def test_formal_gate_rejects_other_checkpoint_device_or_cache_source(self):
        from advpur.methods.sgcif_vae.attack_cache import verify_optimization
        from advpur.methods.sgcif_vae.source import provenance
        from advpur.common.config import ROOT
        from advpur.common.artifacts import file_hash
        from advpur.common.evaluation.arithmetic import arithmetic_identity
        net=build_model({'d':8,'z':16},OFFICIAL_CLASSES)
        system=SGCIFVAE(net,list(range(10))).eval().requires_grad_(False)
        x=torch.rand(2,1,128,128)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'validation.json'
            settings={'encoded_companions':True,'deterministic_vjp':True,'validation_report':str(path)}
            report={'format':'sgcif_vae_attack_cache_validation_v1','checkpoint_sha256':'weights',
                    'manifest_sha256':'data','output_order':list(range(10)),'device':'cpu','torch':str(torch.__version__),
                    'device_name':'cpu','cache_source_sha256':file_hash(ROOT/'src/advpur/methods/sgcif_vae/attack_cache.py'),
                    'source':provenance(),'tested_losses':['ce','margin'],'tested_modes':['no_grad','grad'],
                    'tested_cohort_sizes':[2],
                    'tested_class_indices':list(range(10)),
                    'source_valid':True,'validation_complete':True,'native_arithmetic_repeatable':True,
                    'arithmetic':arithmetic_identity(),
                    'passed':True,'encoded_companions_valid':True,'deterministic_vjp_valid':True}
            path.write_text(json.dumps(report),encoding='utf-8')
            verify_optimization(settings,system,x,'benchmark','weights','data')
            with self.assertRaisesRegex(ValueError,'cohort size'):
                verify_optimization(settings,system,x[:1],'benchmark','weights','data')
            for field in ('checkpoint_sha256','device','cache_source_sha256','arithmetic'):
                wrong=dict(report);wrong[field]='different'
                path.write_text(json.dumps(wrong),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'differs'):
                    verify_optimization(settings,system,x,'benchmark','weights','data')
