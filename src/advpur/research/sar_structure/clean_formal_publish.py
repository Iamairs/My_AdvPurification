"""Publish only the completed clean-preservation study's versioned evidence."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT


def publication_paths():
    return [
        'src/advpur/research/sar_structure/clean_formal_study.py',
        'src/advpur/research/sar_structure/clean_formal_evaluation.py',
        'src/advpur/research/sar_structure/clean_formal_publish.py',
        'scripts/research/sar_structure/clean_formal_preservation.py',
        'tests/research/test_clean_formal_study.py',
        'docs/research/sar_structure/实验记录.md',
        'docs/research/sar_structure/干净图误改实现与运行.md',
        'docs/research/sar_structure/干净图误改结果_2026-12-09.md',
        'docs/research/sar_structure/figures/clean_preservation_20261209',
    ]


def git(*args):
    result = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True,
                            encoding='utf-8', errors='replace', check=True)
    return result.stdout.strip()


def publish_results(root):
    state = json.loads((root / 'formal_state.json').read_text(encoding='utf-8'))
    required = ['screen_confirmation', 'formal_confirmation', 'archive']
    required += [group + '_formal_train' for group in ('d0', 'd1', 'b0', 'b1')]
    required += [f'test_{group}_{seed}' for group in ('d0', 'd1', 'b0', 'b1')
                 for seed in (20261114, 20261208)]
    if any(state['jobs'].get(name, {}).get('status') != 'completed' for name in required):
        raise ValueError('Publication requires every training, confirmation, test and archive job to be completed')
    for relative, expected in state['source'].items():
        if file_hash(ROOT / relative) != expected:
            raise ValueError('Experiment source changed while running; review before publication')
    files = ROOT / 'docs/research/sar_structure/figures/clean_preservation_20261209/files.json'
    manifest = json.loads(files.read_text(encoding='utf-8'))
    for relative, expected in manifest.items():
        if file_hash(files.parent / relative) != expected:
            raise ValueError('Archived evidence changed before publication')
    with (root / 'publication_checks.log').open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest',
                        'tests.research.test_clean_preservation',
                        'tests.research.test_clean_formal_study', '-v'], cwd=ROOT,
                       env={**__import__('os').environ, 'PYTHONPATH': str(ROOT / 'src')},
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    git('diff', '--check')
    # Never commit an unrelated user's staged file, a model, or a cache.
    if git('diff', '--cached', '--name-only'):
        raise ValueError('The Git index contains staged changes; retain the completed report for review')
    if git('branch', '--show-current') != 'main':
        raise ValueError('Expected main; do not publish from another active checkout branch')
    allowed = publication_paths()
    git('add', '--', *allowed)
    staged = git('-c', 'core.quotepath=false', 'diff', '--cached', '--name-only').splitlines()
    for relative in staged:
        if not any(relative == name or relative.startswith(name + '/') for name in allowed):
            raise ValueError('Unexpected staged file in completion publication')
        if Path(relative).suffix.lower() in {'.pt', '.pth', '.ckpt', '.npy', '.npz'}:
            raise ValueError('Weights and raw/cache tensors must stay local')
    if staged:
        body = root / 'publication_commit_message.txt'
        body.write_text(
            'feat: 完成干净图误改匹配实验并归档双种子全量结果\n\n'
            '补齐筛选复核、四组统一10000步训练、独立确认、锁定协议的固定迁移测试与自动恢复。\n'
            '归档逐图CSV、分母、翻错与救回、配对bootstrap、模型与数据身份和适用范围；权重与缓存保留本地。\n'
            '全部预设A/B阶段及完整test已核验完成，定向unittest与git diff检查通过。\n', encoding='utf-8')
        git('commit', '--file', str(body))
    commit = git('rev-parse', 'HEAD')
    git('push', 'origin', 'HEAD:main')
    remote = git('ls-remote', 'origin', 'refs/heads/main').split()[0]
    if remote != commit:
        raise RuntimeError('Remote main does not match the completed publication commit')
    result = {'status': 'pushed', 'commit': commit, 'remote_main': remote,
              'remote': git('remote', 'get-url', 'origin'), 'files': staged}
    atomic_json(root / 'publication.json', result)
    return result
