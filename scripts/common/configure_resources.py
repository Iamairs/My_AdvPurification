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
from advpur.common.config import load_config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bundle',required=True)
    parser.add_argument('--install-pretrained',action='store_true')
    parser.add_argument('--force-config',action='store_true')
    args=parser.parse_args()
    bundle=Path(args.bundle).expanduser().resolve()
    manifest=json.loads((bundle/'export_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format')!='advpur_resource_bundle_v1' or not manifest.get('images_included'):
        raise ValueError('A complete image resource bundle is required')
    for record in manifest['files']:
        path=(bundle/record['output']).resolve()
        if not path.is_relative_to(bundle) or not path.is_file() or file_hash(path)!=record['sha256']:
            raise ValueError(f"Bundle file missing/changed: {record['output']}")
    cfg=load_config('configs/common/verify_existing.yaml')
    for key,path in [('manifest_sha256',bundle/'mstar/conversion_manifest.json'),('classifier_sha256',bundle/'classifier.pt')]:
        if file_hash(path)!=cfg['resources'][key]:raise ValueError('Bundle differs from pinned '+key)
    local=ROOT/'configs/paths.local.yaml'
    paths={'mstar':str(bundle/'mstar'),'base_classifier':str(bundle/'classifier.pt'),
           'base_metrics':str(bundle/'baseline_metrics.json')}
    content=yaml.safe_dump({'paths':paths},allow_unicode=True,sort_keys=False)
    if local.exists() and local.read_text(encoding='utf-8')!=content and not args.force_config:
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
