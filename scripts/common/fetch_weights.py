"""Download or stage explicit baseline assets; no silent unverified overwrite."""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from advpur.common.artifacts import file_hash,atomic_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--asset',required=True,choices=['trans_sar','guided_diffusion_256'])
    args=parser.parse_args()
    assets=json.loads((ROOT/'third_party/assets.json').read_text(encoding='utf-8'))
    asset=assets[args.asset]
    target=(ROOT/asset['path']).resolve()
    if not target.is_relative_to(ROOT/'checkpoints'):
        raise ValueError('Asset destination escaped checkpoints')
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        part=target.with_suffix(target.suffix+'.partial')
        if part.exists():
            raise FileExistsError(f'Interrupted download exists; inspect before removing/retrying: {part}')
        cached=ROOT/asset['source_file'] if asset.get('source_file') else None
        if cached and cached.is_file():
            shutil.copyfile(cached,part)
        else:
            with urlopen(asset['url'],timeout=120) as response,part.open('wb') as stream:
                if 'text/html' in response.headers.get('Content-Type',''):
                    raise ValueError('Download returned HTML, not model weights')
                for chunk in iter(lambda:response.read(1024*1024),b''):
                    stream.write(chunk)
        actual=file_hash(part)
        if asset.get('sha256') and actual!=asset['sha256']:
            raise ValueError('Downloaded asset hash differs from pinned source')
        os.replace(part,target)
    actual=file_hash(target)
    if asset.get('sha256') and actual!=asset['sha256']:
        raise ValueError('Existing asset hash differs')
    atomic_json(target.with_suffix(target.suffix+'.source.json'),{**asset,'actual_sha256':actual,'size':target.stat().st_size})
    print(target)
    print('SHA256='+actual)


if __name__=='__main__':main()
