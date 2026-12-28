"""Validate a portable bundle and configure this checkout without My_AdvDetect."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from advpur.common.artifacts import file_hash
from advpur.common.config import load_config,resolve_path,version_local_paths


def install_config(bundle, manifest, existing):
    """Keep paths for other datasets and the separately trained December v3 reader."""
    bindings = {}
    for version in ('linear', 'v3'):
        cfg=load_config('configs/common/verify_existing.yaml', overlays=[f'configs/common/mstar_{version}.yaml'])
        bindings[cfg['dataset']['version']] = (version, cfg['resources'])
    if manifest.get('dataset_version') not in bindings:
        raise ValueError('Unknown MSTAR bundle version')
    version, expected = bindings[manifest['dataset_version']]
    for key,path in [('manifest_sha256',bundle/'mstar/conversion_manifest.json'),('classifier_sha256',bundle/'classifier.pt')]:
        if file_hash(path)!=expected[key] or manifest.get(key)!=expected[key]:
            raise ValueError('Bundle differs from pinned '+key)
    config = version_local_paths(existing)
    paths = config.setdefault('paths', {})
    paths['mstar_'+version]=str(bundle/'mstar')
    paths['classifier_'+version]=str(bundle/'classifier.pt')
    if version=='v3':
        metrics=bundle/'baseline_metrics.json'
        paths['metrics_v3']=str(metrics) if metrics.is_file() else None
    return config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',required=True)
    parser.add_argument('--install-pretrained',action='store_true')
    parser.add_argument('--force-config',action='store_true')
    args=parser.parse_args()
    bundle=resolve_path(args.bundle)
    manifest=json.loads((bundle/'export_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format')!='advpur_resource_bundle_v1' or not manifest.get('images_included'):
        raise ValueError('A complete image resource bundle is required')
    for record in manifest['files']:
        path=(bundle/record['output']).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or file_hash(path)!=record['sha256']:
            raise ValueError(f"Bundle file missing/changed: {record['output']}")
    local=ROOT/'configs/paths.local.yaml'
    existing=(yaml.safe_load(local.read_text(encoding='utf-8')) or {}) if local.exists() else {}
    config=install_config(bundle,manifest,existing)
    content=yaml.safe_dump(config,allow_unicode=True,sort_keys=False)
    if local.exists() and existing!=config and not args.force_config:
        raise FileExistsError('Existing paths.local.yaml differs; inspect or use --force-config')
    assets=json.loads((ROOT/'third_party/assets.json').read_text(encoding='utf-8'))
    if args.install_pretrained:
        for name,asset in manifest.get('assets',{}).items():
            known=assets.get(name)
            if not known or asset['install_to']!=known['path']:raise ValueError('Unknown asset destination')
            source=(bundle/asset['file']).resolve()
            target=(ROOT/known['path']).resolve()
            if not source.is_relative_to(bundle) or not target.is_relative_to(ROOT/'checkpoints'):
                raise ValueError('Asset escaped resource directories')
            digest=file_hash(source)
            if digest!=asset['sha256'] or (known.get('sha256') and digest!=known['sha256']):raise ValueError('Asset hash mismatch')
            if target.exists() and file_hash(target)!=digest:raise FileExistsError('Existing asset differs')
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copyfile(source,target)
    local.write_text(content,encoding='utf-8')
    print(local)
    print('Verified dataset: '+manifest['dataset_version'])


if __name__=='__main__':main()
