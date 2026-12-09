"""Run the already-locked clean-preservation tests on two GPUs, then resume archival.

Each model/seed job has exactly one worker. The original controller must be
stopped at an evaluation checkpoint before launching this coordinator.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.research.sar_structure.clean_formal_study import study_lock, wait_for_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--worker', type=int, choices=(0, 1))
    args = parser.parse_args()
    root = args.root.resolve()
    state = json.loads((root / 'formal_state.json').read_text(encoding='utf-8'))
    if any(file_hash(ROOT / name) != expected for name, expected in state['source'].items()):
        raise ValueError('Locked experiment source changed')
    if args.worker is not None:
        import torch
        from advpur.research.sar_structure.clean_formal_evaluation import evaluate_test
        gpu = args.worker
        # Disjoint ownership. GPU1 retains the existing d0 partial journals;
        # GPU0 computes the later jobs while GPU1 continues the first half.
        groups = ('b1', 'b0') if gpu == 0 else ('d0', 'd1')
        torch.set_num_threads(2)
        seed_everything(state['config']['clean_preservation']['training_seed'])
        torch.cuda.set_device(gpu)
        started = time.time()
        progress = root / f'parallel_gpu{gpu}.json'
        for group in groups:
            for seed in (20261114, 20261208):
                atomic_json(progress, {'status': 'running', 'gpu': gpu, 'pid': __import__('os').getpid(),
                                      'group': group, 'seed': seed, 'started_at': started, 'updated_at': time.time()})
                wait_for_gpu(gpu, 7000)
                result = evaluate_test(state['config'], root, group, seed, torch.device(f'cuda:{gpu}'),
                                       root / 'test_protocol.lock.json')
                print(group, seed, result, flush=True)
        atomic_json(progress, {'status': 'completed', 'gpu': gpu, 'finished_at': time.time()})
        return
    # Hold the original controller lock for the entire parallel evaluation.
    with study_lock(root / 'formal_controller.lock'):
        children = []
        streams = []
        for gpu in (0, 1):
            stream = (root / f'parallel_gpu{gpu}.log').open('a', encoding='utf-8')
            streams.append(stream)
            children.append(subprocess.Popen([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()),
                                              '--root', str(root), '--worker', str(gpu)],
                                             cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
        while any(child.poll() is None for child in children):
            codes = [child.poll() for child in children]
            atomic_json(root / 'parallel_heartbeat.json', {'status': 'running', 'updated_at': time.time(),
                                                         'workers': [{'pid': c.pid, 'gpu': g, 'exit_code': codes[g]}
                                                                     for g, c in enumerate(children)]})
            time.sleep(15)
        codes = [child.returncode for child in children]
        for stream in streams:
            stream.close()
        if any(code != 0 for code in codes):
            atomic_json(root / 'parallel_heartbeat.json', {'status': 'needs_attention', 'exit_codes': codes})
            raise RuntimeError(f'Parallel test worker failed: {codes}; inspect per-GPU logs')
        atomic_json(root / 'parallel_heartbeat.json', {'status': 'tests_completed', 'updated_at': time.time()})
    # Existing controller verifies completed files, updates its own job state,
    # archives all results and uses its original authorized publish-on-complete.
    command = [sys.executable, '-X', 'utf8', str(ROOT / 'scripts/research/sar_structure/clean_formal_preservation.py'),
               '--root', str(root), '--gpu', '1', '--minimum-free-mib', '7000',
               '--classifier', state['config']['paths']['base_classifier'], '--publish-on-complete']
    with (root / 'formal_controller.stdout.log').open('a', encoding='utf-8') as out, \
         (root / 'formal_controller.stderr.log').open('a', encoding='utf-8') as err:
        subprocess.run(command, cwd=ROOT, stdout=out, stderr=err, check=True)
    atomic_json(root / 'parallel_heartbeat.json', {'status': 'completed', 'updated_at': time.time()})


if __name__ == '__main__':
    main()
