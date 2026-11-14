"""Download author ResNet AT/TR weights; keep weights out of Git and outputs."""
from pathlib import Path
import argparse
import json
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import ROOT, resolve_path


def fetch(variant):
    asset = json.loads((ROOT/'third_party/assets.json').read_text(encoding='utf-8'))['sgcif_vae_resnet_'+variant]
    target = resolve_path(asset['path'])
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        temp = target.with_suffix('.download')
        url = 'https://drive.usercontent.google.com/download?id='+asset['google_drive_id']+'&export=download&confirm=t'
        request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(request, timeout=45) as response:
            if 'text/html' in response.headers.get('Content-Type', ''):
                raise RuntimeError('Google Drive returned a confirmation/login page; download the author link manually')
            with temp.open('wb') as stream:
                while chunk := response.read(1024*1024):
                    stream.write(chunk)
        digest = file_hash(temp)
        if asset.get('sha256') and digest != asset['sha256']:
            raise ValueError('Author checkpoint changed; retain the .download file for inspection; do not silently replace provenance')
        temp.replace(target)
    digest = file_hash(target)
    if asset.get('sha256') and digest != asset['sha256']:
        raise ValueError('Existing official checkpoint hash mismatch')
    record = {'path': str(target), 'sha256': digest, 'source': asset,
              'status': 'downloaded; official model inspection is separate from local dataset reproduction'}
    atomic_json(target.with_suffix('.provenance.json'), record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['at', 'tr', 'all'], default='all')
    args = parser.parse_args()
    for variant in (('at', 'tr') if args.variant == 'all' else (args.variant,)):
        fetch(variant)
