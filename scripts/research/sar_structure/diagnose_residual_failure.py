"""Read-only validation probe of the completed residual-correction failure.

Uses 20 class-stratified diagnostic IDs and a shared cached frozen prefix.
Moment restoration is a privileged diagnostic using the baseline output.
"""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch
from advpur.common.artifacts import atomic_json, file_hash
from advpur.research.sar_structure.paired_study import load_pairs, make_base, classifier, corrected, batch
from advpur.research.sar_structure.paired_trajectory import sample_drive, initial_state, euler_states, entrance_index, output_image


def statistics(image, reference):
    x, y = image.flatten(1), reference.flatten(1)
    xm, ym = x.mean(1), y.mean(1)
    xc, yc = x - xm[:, None], y - ym[:, None]
    slope = (xc * yc).mean(1) / yc.square().mean(1).clamp_min(1e-9)
    residual = xc - slope[:, None] * yc
    edge = ((image[..., 1:, :] - image[..., :-1, :]).square().flatten(1).mean(1)
            + (image[..., :, 1:] - image[..., :, :-1]).square().flatten(1).mean(1)) / 2
    return {'mean': xm, 'std': xc.square().mean(1).sqrt(), 'mse': (x-y).square().mean(1),
            'slope_to_reference': slope, 'offset_to_reference': xm - slope * ym,
            'affine_residual_mse': residual.square().mean(1), 'edge_rms': edge.sqrt(),
            'out_of_range': ((x < 0) | (x > 1)).float().mean(1)}


def main():
    torch.set_num_threads(2)
    device = torch.device('cuda:1')
    torch.cuda.set_device(device)
    run = ROOT / 'outputs/diffpure/research_paired_trajectory/study_20261208_recovery_v3'
    destination = ROOT / 'outputs/diffpure/research_paired_trajectory/failure_probe_20261210'
    destination.mkdir(parents=True, exist_ok=True)
    state = json.loads((run / 'state.json').read_text(encoding='utf-8'))
    for name, digest in state['source'].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError('Experiment source changed')
    import yaml
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8'))
    data, pairs = load_pairs(config, 'val')
    split = json.loads((run / 'validation_split.json').read_text(encoding='utf-8'))
    indices = []
    for label in data.classes:
        indices += [i for i in split['indices']['diagnostic'] if data.records[i]['class'] == label][:2]
    clean, adversarial, labels, ids = batch(pairs, indices, device)
    base, base_info = make_base(config, device)
    clf, clf_info = classifier(config, data, device)
    drive = sample_drive(base, clean, 20261210)
    start = entrance_index(base, drive, config['research_paired_trajectory']['interval'])
    rows, summary, trajectories = [], {}, {}
    with torch.no_grad():
        reference_path = euler_states(base, initial_state(base, clean, drive.noise), drive)
        prefix = reference_path[start]
        baseline = output_image(base, reference_path[-1], clean.shape)
        prefix_adv = euler_states(base, initial_state(base, adversarial, drive.noise), drive, stop=start)[-1]
        base_prediction = clf(baseline).argmax(1)
        for name in ('b0', 'b1', 'b2_001', 'b3_001', 'b2_01', 'b3_01', 'b2_1', 'b3_1'):
            parameters = None
            if name == 'b0':
                purifier = base
            else:
                checkpoint = run / 'training' / name / 'last.pt'
                saved = torch.load(checkpoint, map_location=device, weights_only=True)
                purifier, branch = corrected(base, config['research_paired_trajectory'], saved['branch'])
                parameters = {'sha256': file_hash(checkpoint)}
            drift_observations = []

            def observe(_module, args, output):
                state, epsilon, clock = args
                rms = lambda v: v.square().flatten(1).mean(1).sqrt()
                forward_t = clock.float()
                beta = .1 + 19.9 * forward_t
                sigma = (1 - torch.exp(-.5 * 19.9 * forward_t.square() - .1 * forward_t)).sqrt()
                drift_observations.append({'time': float(clock[0]), 'residual_rms': float(rms(output).mean()),
                    'epsilon_rms': float(rms(epsilon).mean()),
                    'residual_to_epsilon': float((rms(output)/rms(epsilon).clamp_min(1e-8)).mean()),
                    'image_step_correction_rms': float((rms(output)*beta/sigma*.001/2).mean())})

            hook = None if name == 'b0' else branch.register_forward_hook(observe)
            path = reference_path[start:] if name == 'b0' else euler_states(purifier, prefix, drive, start=start)
            output = output_image(purifier, path[-1], clean.shape)
            hook.remove() if hook is not None else None
            attack_path = euler_states(purifier, prefix_adv, drive, start=start)
            attack_output = output_image(purifier, attack_path[-1], clean.shape)
            clean_stats, baseline_stats = statistics(output, clean), statistics(output, baseline)
            # Preserve each output's spatial pattern; replace only global mean/std
            # with the baseline's moments. This uses a second model as reference.
            moments = lambda x: (x.mean((1,2,3), keepdim=True), x.std((1,2,3), correction=0, keepdim=True))
            mu, sd = moments(output)
            base_mu, base_sd = moments(baseline)
            restored = (output-mu)/sd.clamp_min(1e-6)*base_sd+base_mu
            logits, predictions = clf(output), clf(output).argmax(1)
            restored_prediction = clf(restored).argmax(1)
            other = logits.clone();other.scatter_(1, labels[:,None], -torch.inf)
            margin = logits.gather(1, labels[:,None]).squeeze(1)-other.amax(1)
            for i, sid in enumerate(ids):
                row = {'group':name, 'sample_id':sid, 'label':int(labels[i]),
                       'prediction':int(predictions[i]), 'correct':int(predictions[i]==labels[i]),
                       'baseline_correct':int(base_prediction[i]==labels[i]),
                       'baseline_moment_restore_correct':int(restored_prediction[i]==labels[i]),
                       'margin':float(margin[i]),
                       'paired_output_mse':float((output[i]-attack_output[i]).square().mean())}
                row.update({k:float(v[i]) for k,v in clean_stats.items()})
                row.update({'to_baseline_'+k:float(v[i]) for k,v in baseline_stats.items()})
                rows.append(row)
            selected = [r for r in rows if r['group']==name]
            summary[name] = {key:float(np.mean([r[key] for r in selected])) for key in selected[0]
                             if key not in ('group','sample_id')}
            summary[name].update(count=len(ids),correct=int((predictions==labels).sum()),
                                 baseline_moment_restore_correct=int((restored_prediction==labels).sum()),
                                 prediction_histogram=torch.bincount(predictions,minlength=10).tolist(),
                                 per_step_correction=drift_observations, checkpoint=parameters)
            trajectories[name] = output.cpu().numpy()
            print(name, summary[name]['correct'], summary[name]['baseline_moment_restore_correct'],
                  'std=',summary[name]['std'],'slope=',summary[name]['to_baseline_slope_to_reference'],flush=True)
        np.savez_compressed(destination / 'images.npz', clean=clean.cpu().numpy(), baseline=baseline.cpu().numpy(), **trajectories)
    with (destination/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(destination/'summary.json',{'models':summary,'ids':ids,'indices':indices,'seed':20261210,
        'base':base_info,'classifier':clf_info,'prefix_start_index':start,'times':drive.times[start:].tolist(),
        'scope':'20 stratified diagnostic validation IDs, one new seed; read-only mechanism probe; no training/test selection',
        'moment_restore':'Privileged baseline-output moments, no clipping; diagnostic only, not a defence result',
        'script_sha256':file_hash(Path(__file__))})


if __name__ == '__main__':
    main()
