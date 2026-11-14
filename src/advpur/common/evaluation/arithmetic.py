"""Explicit numerical execution conditions, scoped to evaluation only."""
from contextlib import contextmanager
import os

import torch


def prepare_environment(policy):
    if policy not in {'default', 'strict_fp32'}:
        raise ValueError('Unknown evaluation arithmetic policy: '+str(policy))
    if policy == 'strict_fp32':
        # Called before any model/CUBLAS work by both the CLI and validator.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def arithmetic_identity():
    return {'cudnn_allow_tf32':bool(torch.backends.cudnn.allow_tf32),
            'matmul_allow_tf32':bool(torch.backends.cuda.matmul.allow_tf32),
            'cudnn_deterministic':bool(torch.backends.cudnn.deterministic),
            'cudnn_benchmark':bool(torch.backends.cudnn.benchmark),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only':torch.is_deterministic_algorithms_warn_only_enabled(),
            'float32_matmul_precision':torch.get_float32_matmul_precision(),
            'cublas_workspace':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


@contextmanager
def evaluation_arithmetic(policy='default'):
    before=arithmetic_identity()
    prepare_environment(policy)
    try:
        if policy == 'strict_fp32':
            torch.backends.cudnn.allow_tf32=False
            torch.backends.cuda.matmul.allow_tf32=False
            torch.set_float32_matmul_precision('highest')
            torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.benchmark=False
            torch.use_deterministic_algorithms(True, warn_only=False)
        yield {'policy':policy, **arithmetic_identity()}
    finally:
        torch.backends.cudnn.allow_tf32=before['cudnn_allow_tf32']
        torch.backends.cuda.matmul.allow_tf32=before['matmul_allow_tf32']
        torch.set_float32_matmul_precision(before['float32_matmul_precision'])
        torch.backends.cudnn.deterministic=before['cudnn_deterministic']
        torch.backends.cudnn.benchmark=before['cudnn_benchmark']
        torch.use_deterministic_algorithms(before['deterministic_algorithms'],warn_only=before['deterministic_warn_only'])
        if before['cublas_workspace'] is None:
            os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:
            os.environ['CUBLAS_WORKSPACE_CONFIG']=before['cublas_workspace']
