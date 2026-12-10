"""Read-only strength intervention on the same 20 validation diagnostic IDs.

Run diagnose_residual_failure.py first. Scaling is a causal diagnostic, not a
selected defence configuration or a test-set result.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

import json
import torch
import yaml
from advpur.common.artifacts import atomic_json
from advpur.research.sar_structure.paired_study import load_pairs, make_base, classifier, corrected, batch
from advpur.research.sar_structure.paired_trajectory import sample_drive, initial_state, euler_states, entrance_index, output_image


def main():
    root = ROOT / 'outputs/diffpure/research_paired_trajectory/study_20261208_recovery_v3'
    dest = ROOT / 'outputs/diffpure/research_paired_trajectory/failure_probe_20261210'
    config = yaml.safe_load((root / 'config.resolved.yaml').read_text(encoding='utf-8'))
    prior = json.loads((dest / 'summary.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2)
    device = torch.device('cuda:1')
    torch.cuda.set_device(device)
    data, pairs = load_pairs(config, 'val')
    clean, adv, labels, ids = batch(pairs, prior['indices'], device)
    base, _ = make_base(config, device)
    clf, _ = classifier(config, data, device)
    result = []
    with torch.no_grad():
        drive = sample_drive(base, clean, 20261210)
        start = entrance_index(base, drive, config['research_paired_trajectory']['interval'])
        prefix = euler_states(base, initial_state(base, clean, drive.noise), drive, stop=start)[-1]
        for group in ('b1', 'b3_1'):
            saved = torch.load(root / 'training' / group / 'last.pt', map_location=device, weights_only=True)
            purifier, branch = corrected(base, config['research_paired_trajectory'], saved['branch'])
            for strength in (0., .1, .25, .5, 1.):
                handle = branch.register_forward_hook(lambda _m, _i, y, strength=strength: y * strength)
                path = euler_states(purifier, prefix, drive, start=start)
                output = output_image(purifier, path[-1], clean.shape)
                predictions = clf(output).argmax(1)
                row = {'group': group, 'strength': strength, 'correct': int((predictions == labels).sum()),
                       'count': len(labels), 'mse': float((output-clean).square().mean()),
                       'spatial_std': float(output.flatten(1).std(1, correction=0).mean())}
                if strength == 1.:
                    replay = purifier(clean[:2], noise=drive.noise[:2], brownian_entropy=drive.seed)
                    d2 = sample_drive(purifier, clean[:2], 20261210)
                    full = euler_states(purifier, initial_state(purifier, clean[:2], d2.noise), d2)
                    error = float((replay-output_image(purifier, full[-1], clean[:2].shape)).abs().max())
                    row['standard_vs_replay_max_abs_error'] = error
                    if error > 1e-5:
                        raise ValueError('Corrected standard sampler and replay differ')
                handle.remove()
                result.append(row)
                print(row, flush=True)
    atomic_json(dest / 'strength_intervention.json', {
        'scope': 'read-only diagnostic on same 20 validation IDs; not test tuning or selected defence',
        'results': result})


if __name__ == '__main__':
    main()
