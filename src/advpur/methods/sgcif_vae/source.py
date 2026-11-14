"""Load original definitions without importing unrelated baselines or logging packages.

Only import destinations are rewritten. No upstream model/loss statements are changed.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import types

from ...common.config import ROOT

COMMIT = '11125c64f9183fceac7ed51ecb577d4896cd53b1'
SOURCE = ROOT / 'third_party/sgcif_vae'
PREFIX = '_advpur_sgcif_vae'
FILES = ('training/model/sgcif/sg.py', 'training/model/sgcif/vig.py',
         'training/model/standard/backbone.py', 'training/loss_fns.py',
         'training/utils/hsic.py', 'training/utils/train_utils.py', 'training/attack/pgd.py')
EXPECTED_HASHES = dict(zip(FILES, (
    '2097242f0e85378cb9a0a726387d7f4301090c4247996a1290425b2c4913c94a',
    '09a49557a1e836501b6940a778f3a7f408327215870e1e22331dfb5ab939b102',
    '2bbadb8c5d3f40cedbf92edd57c02b00d5e1c614fa40cef880e861c08059e1c2',
    'cd1a33e5bc52d1584df590e694f5dfacc2fe883a8999c796200f3718b570982f',
    'ee1aa6863bef72e5cb5c84ee035feb8ab8d668aa13153e6e87befa29bc99d8bd',
    '24874723e9a4dc8e1b9482bffb13f150e5c958437c0cfe5677f7367457a7aa45',
    '41531a66d73459370df34ebdfdf8546fe91790f61dbc8b579807098d0c26fb6e',
)))


def provenance():
    missing = [name for name in FILES if not (SOURCE / name).is_file()]
    if missing:
        raise FileNotFoundError('SGCIF-VAE source missing; run python scripts/common/fetch_sources.py: ' + ', '.join(missing))
    # read_text normalizes CRLF, keeping source identity portable across Windows/Linux.
    hashes = {name: hashlib.sha256((SOURCE / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest() for name in FILES}
    if hashes != EXPECTED_HASHES:
        raise ValueError('SGCIF-VAE upstream source changed; restore the pinned commit instead of claiming original alignment')
    return {'repository': 'https://github.com/jialinlvcn/SGCIF-VAE', 'commit': COMMIT,
            'text_sha256': hashes, 'loader': 'original definitions; isolated import paths only'}


def _package(name):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
    return module


def _load(name, filename, imports=None, functions=None):
    path = SOURCE / filename
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    if functions:
        tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) or
                     isinstance(n, ast.FunctionDef) and n.name in functions]
        # These functions need only torch/nn/F, not tqdm/logging and unrelated utils.
        tree.body = [n for n in tree.body if not isinstance(n, ast.ImportFrom) or n.module != 'tqdm']
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (imports or {}):
            node.module = imports[node.module]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition('.')[0]
    sys.modules[name] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    return module


@lru_cache(maxsize=1)
def modules():
    provenance()
    for name in (PREFIX, PREFIX+'.model', PREFIX+'.model.sgcif', PREFIX+'.model.standard'):
        _package(name)
    vig = _load(PREFIX+'.model.sgcif.vig', FILES[1])
    backbone = _load(PREFIX+'.model.standard.backbone', FILES[2])
    sys.modules[PREFIX+'.model.standard'].opt_backbone = backbone.opt_backbone
    model = _load(PREFIX+'.model.sgcif.sg', FILES[0],
                  {'model.sgcif.vig': PREFIX+'.model.sgcif.vig', 'model.standard': PREFIX+'.model.standard'})
    hsic = _load(PREFIX+'.hsic', FILES[4])
    support = _load(PREFIX+'.loss_support', FILES[5], functions={'advt', 'trades'})
    loss = _load(PREFIX+'.loss_fns', FILES[3], {'utils': PREFIX+'.loss_support', 'utils.hsic': PREFIX+'.hsic'})
    pgd = _load(PREFIX+'.pgd', FILES[6])
    return types.SimpleNamespace(model=model, vig=vig, backbone=backbone, hsic=hsic, support=support, loss=loss, pgd=pgd)
