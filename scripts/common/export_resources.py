"""Export existing MSTAR resources for another machine; originals are only read."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from advpur.common.config import load_config,resolve_path
from advpur.common.artifacts import atomic_json,file_hash
from advpur.common.data.mstar import MstarDataset,validate_dataset_config


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/common/verify_existing.yaml')
    parser.add_argument('--destination',required=True)
    parser.add_argument('--with-images',action='store_true')
    parser.add_argument('--with-pretrained',action='store_true')
    parser.add_argument('--zip',action='store_true')
    args=parser.parse_args()
    cfg=load_config(args.config)
    if cfg.get('dataset',{}).get('type','mstar') != 'mstar':
        raise ValueError('This exporter packages existing MSTAR resources only; CIFAR downloads and generic folder datasets use their own configured roots')
    target=resolve_path(args.destination)
    if target.exists():raise FileExistsError('Export destination must be new to avoid overwriting resources')
    records=[]
    data=resolve_path(cfg['paths']['mstar'])
    datasets=[MstarDataset(data,split) for split in ['train','val','test']]
    for dataset in datasets:validate_dataset_config(dataset,cfg)
    classifier=resolve_path(cfg['paths']['base_classifier'])
    if file_hash(classifier)!=cfg['resources']['classifier_sha256']:
        raise ValueError('Classifier differs from pinned resource')
    files=[(resolve_path(cfg['paths']['base_classifier']),'classifier.pt'),(data/'conversion_manifest.json','mstar/conversion_manifest.json'),(data/'dataset_summary.json','mstar/dataset_summary.json')]
    metrics=cfg['paths'].get('base_metrics')
    if metrics and resolve_path(metrics).is_file():files.append((resolve_path(metrics),'baseline_metrics.json'))
    if args.with_images:
        files += [(data/r['output'],'mstar/'+r['output']) for dataset in datasets for r in dataset.records]
    assets={}
    if args.with_pretrained:
        for name,asset in json.loads((ROOT/'third_party/assets.json').read_text(encoding='utf-8')).items():
            source=ROOT/asset['path']
            if not source.is_file():continue
            digest=file_hash(source)
            if asset.get('sha256') and digest!=asset['sha256']:raise ValueError('Pretrained asset mismatch')
            output=f'pretrained/{name}{source.suffix}'
            assets[name]={'file':output,'install_to':asset['path'],'sha256':digest}
            files.append((source,output))
    archive=target.with_suffix('.zip')
    if args.zip and archive.exists():raise FileExistsError(archive)
    target.mkdir(parents=True)
    for source,name in files:
        destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        digest=file_hash(source)
        if digest != file_hash(destination):raise IOError('Export hash verification failed')
        records.append({'output':Path(name).as_posix(),'sha256':digest,'bytes':source.stat().st_size})
    atomic_json(target/'export_manifest.json',{'format':'advpur_resource_bundle_v1','files':records,'images_included':args.with_images,
        'dataset_version':datasets[0].dataset_version,'manifest_sha256':datasets[0].manifest_sha256,
        'classifier_sha256':file_hash(classifier),'counts':{d.split:len(d) for d in datasets},'assets':assets})
    if args.zip:
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as stream:
            for path in sorted(target.rglob('*')):
                if path.is_file():stream.write(path,path.relative_to(target).as_posix())
        print('ARCHIVE='+str(archive));print('SHA256='+file_hash(archive))
    print(target)


if __name__=='__main__':main()
