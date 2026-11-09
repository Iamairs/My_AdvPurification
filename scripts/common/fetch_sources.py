"""Restore precisely pinned upstream sources without modifying an existing checkout."""
from pathlib import Path
import json
import subprocess

ROOT=Path(__file__).resolve().parents[2]

if __name__ == '__main__':
    for item in json.loads((ROOT/'third_party/sources.json').read_text(encoding='utf-8')):
        target=(ROOT/item['path']).resolve()
        if not target.is_relative_to(ROOT/'third_party'):
            raise ValueError('Source path escaped third_party')
        if target.exists():
            actual=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
            if actual != item['commit']:
                raise ValueError(f'Existing source revision differs: {target}')
            status=subprocess.check_output(['git','-C',str(target),'status','--porcelain','--untracked-files=all'],text=True)
            changes=[]
            for line in status.splitlines():
                path=Path(line[3:].strip('"'))
                # Importing an upstream module can create bytecode caches. These
                # are not source modifications; all other changes still fail.
                if line.startswith('?? ') and '__pycache__' in path.parts and path.suffix == '.pyc':
                    continue
                changes.append(line)
            if changes:
                raise ValueError(f'Existing upstream checkout is modified: {target}')
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run(['git','clone','--no-checkout',item['url'],str(target)],check=True)
            subprocess.run(['git','-C',str(target),'checkout','--detach',item['commit']],check=True)
        print(item['name'],item['commit'])
