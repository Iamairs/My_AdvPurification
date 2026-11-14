import unittest

import torch

from advpur.common.evaluation.arithmetic import arithmetic_identity, evaluation_arithmetic


class ArithmeticTests(unittest.TestCase):
    def test_strict_execution_preserves_input_gradient_and_restores_flags_on_error(self):
        before=arithmetic_identity()
        with self.assertRaisesRegex(RuntimeError,'fixture interruption'):
            with evaluation_arithmetic('strict_fp32') as actual:
                self.assertEqual(actual['policy'],'strict_fp32')
                self.assertFalse(actual['cudnn_allow_tf32'])
                self.assertFalse(actual['matmul_allow_tf32'])
                self.assertTrue(actual['deterministic_algorithms'])
                self.assertFalse(actual['deterministic_warn_only'])
                self.assertEqual(actual['cublas_workspace'],':4096:8')
                x=torch.tensor([.3],requires_grad=True)
                torch.testing.assert_close(torch.autograd.grad(x.square().sum(),x)[0],2*x)
                raise RuntimeError('fixture interruption')
        self.assertEqual(before,arithmetic_identity())

    def test_default_keeps_existing_execution_and_invalid_policy_is_rejected(self):
        before=arithmetic_identity()
        with evaluation_arithmetic('default') as actual:
            self.assertEqual({k:v for k,v in actual.items() if k!='policy'},before)
        with self.assertRaisesRegex(ValueError,'Unknown evaluation arithmetic'):
            with evaluation_arithmetic('invalid'):pass
        self.assertEqual(before,arithmetic_identity())
