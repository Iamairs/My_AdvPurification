"""Audit and archive the completed December 13 DDIM validation screening."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import ROOT


def main():
    source = ROOT / 'outputs/diffpure/research_observation_constraints/2026-12-13/validation_413'
    target = ROOT / 'docs/research/sar_structure/figures/observation_constraints_20261213'
    target.mkdir(parents=True, exist_ok=True)
    run = json.loads((source / 'run.json').read_text(encoding='utf-8'))
    assert run['status'] == 'completed' and run['count'] == 413
    assert file_hash(source / 'validation_screening.csv') == run['csv_sha256']
    with (source / 'validation_screening.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 413*2*2*2*4 == run['rows']
    keys = [(r['sample_id'], r['noise_level'], r['seed'], r['input'], r['group']) for r in rows]
    assert len(set(keys)) == len(keys)
    assert {r['sample_id'] for r in rows} == set(run['samples'])
    for r in rows:
        assert int(r['nfe']) == 30
        for k, v in r.items():
            if k not in {'sample_id', 'input', 'group'}:
                assert math.isfinite(float(v)), (k, v)
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r['noise_level'], r['seed'], r['input'], r['group'])].append(r)
    summary = json.loads((source / 'summary.json').read_text(encoding='utf-8'))
    for s in summary:
        group = by_group[(str(s['noise_level']), str(s['seed']), s['input'], s['group'])]
        base = {r['sample_id']: r for r in by_group[(str(s['noise_level']), str(s['seed']), s['input'], 'ordinary')]}
        assert len(group) == s['count'] == 413
        assert sum(int(r['correct']) for r in group) == s['correct']
        assert sum(int(r['correct']) and not int(base[r['sample_id']]['correct']) for r in group) == s['rescued']
        assert sum(not int(r['correct']) and int(base[r['sample_id']]['correct']) for r in group) == s['ruined']
        denominator = sum(int(r['certified_relation_count']) for r in group)
        assert denominator == s['relations']
        for key, column in [('flip_rate','flip_count'), ('violation_rate','certified_relation_violation_count')]:
            assert abs(sum(int(r[column]) for r in group)/denominator-s[key]) < 1e-12
    # Keep the original run intact. Omit the invalid derived field in the publication copy.
    bad_column = 'correct_sign_below_bound_count'
    fields = [k for k in rows[0] if k != bad_column]
    with (target / 'validation_screening.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    public_run = json.loads(json.dumps(run))
    public_run['prior']['path'] = 'outputs/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-04/benchmark__s20261114__142522_6746c716/checkpoints/best.pt'
    public_run['classifier']['path'] = 'external local classifier checkpoint (identity fixed by SHA-256)'
    public_run['dataset']['root'] = 'external local MSTAR SOC v3 dataset'
    public_run['config']['paths']['mstar'] = 'external local MSTAR SOC v3 dataset'
    public_run['config']['paths']['base_classifier'] = 'external local classifier checkpoint'
    public_run['config']['paths']['base_metrics'] = 'external local baseline metrics'
    public_run['config']['dataset']['root'] = 'external local MSTAR SOC v3 dataset'
    public_run['config']['dataset']['baseline_metrics'] = 'external local baseline metrics'
    public_run['config']['classifier']['checkpoint'] = 'external local classifier checkpoint'
    public_run['config']['classifier']['base_checkpoint'] = 'external local classifier checkpoint'
    public_run['config']['diffusion']['checkpoint'] = public_run['prior']['path']
    public_run['config']['config_source'] = 'configs/experiments/research/sar_structure/mstar_observation_constraints.yaml'
    public_run['prior']['load_info']['path'] = public_run['prior']['path']
    atomic_json(target / 'run.json', public_run)
    shutil.copyfile(source / 'summary.json', target / 'summary.json')
    atomic_json(target / 'audit.json', dict(status='passed', source='outputs/diffpure/research_observation_constraints/2026-12-13/validation_413', rows=len(rows),
        unique_samples=413, group_denominator=413, seeds=run['seeds'],
        source_csv_sha256=run['csv_sha256'], published_csv_sha256=file_hash(target/'validation_screening.csv'),
        excluded_column=bad_column,
        reason='Invalid subtraction of strict sign flips from tolerance-based violations; raw counts and all classification results remain valid.',
        source_identity=run['source_sha256'],
        checks=['unique complete sample-condition keys', 'finite numbers', '413 per group',
                '30 actual model calls', 'correct/rescued/ruined recounted', 'rates recomputed']))
    aggregate = []
    for level in (60, 120):
        for case in ('clean','pgd10'):
            for group in run['groups']:
                selected=[s for s in summary if s['noise_level']==level and s['input']==case and s['group']==group]
                count=sum(s['count'] for s in selected)
                denominator=sum(s['relations'] for s in selected)
                aggregate.append(dict(noise_level=level,input=case,group=group,count=count,
                    correct=sum(s['correct'] for s in selected),
                    rescued=sum(s['rescued'] for s in selected), ruined=sum(s['ruined'] for s in selected),
                    flip_rate=sum(s['flip_rate']*s['relations'] for s in selected)/denominator,
                    violation_rate=sum(s['violation_rate']*s['relations'] for s in selected)/denominator,
                    mse_to_clean=sum(s['mse_to_clean']*s['count'] for s in selected)/count,
                    paired_output_mse=sum(s['paired_output_mse']*s['count'] for s in selected)/count,
                    seconds_per_image=sum(s['seconds_per_image']*s['count'] for s in selected)/count))
    atomic_json(target/'aggregate.json',aggregate)
    print(json.dumps(aggregate,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
