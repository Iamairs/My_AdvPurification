"""Offline expert datasets, matching released stage-wise expert training."""
import json
from pathlib import Path

import numpy as np
import torch

from ...common.artifacts import atomic_json,file_hash,json_hash
from ...common.config import resolve_path
from ...common.data import MstarDataset,make_loader,dataset_fingerprint,validate_dataset_config
from ...common.models.classifier import load_classifier
from ...common.attacks.pgd import pgd_eot
from ..factory import make_purifier


def build_expert_data(config,run,device):
    purifier,prior=make_purifier(config,device)
    train=MstarDataset(config['paths']['mstar'],'train',config['limits'].get('train'))
    validate_dataset_config(train,config)
    classifier,info=load_classifier(config['paths']['base_classifier'],device,train.classes,expected_data=dataset_fingerprint(train))
    manifest_hash=file_hash(train.manifest_path)
    recipe={'prior':prior,'attack_classifier':info,'attack':config['rrpd']['training_attack'],
            'purification':config['purification'],'seed':config['seed'],'profile':config['profile'],
            'source_manifest_sha256':manifest_hash,'source_train_fingerprint':dataset_fingerprint(train),
            'limits':config['limits'],'code':run.meta['source_sha256']}
    destination=resolve_path(config['paths']['data'])/'derived/rrpd'/config['dataset']['name']/json_hash(recipe)[:16]
    if destination.exists():
        raise FileExistsError(f'Offline expert data already exists; inspect its manifest and reuse explicitly: {destination}')
    records={'adversarial':[],'purified':[]}
    for split in ['train','val']:
        dataset=MstarDataset(config['paths']['mstar'],split,config['limits'].get(split))
        for x,y,ids in make_loader(dataset,{'batch_size':config['evaluation']['batch_size'],'workers':0}):
            x,y=x.to(device),y.to(device)
            xa=pgd_eot(classifier,x,y,config['rrpd']['training_attack'])
            with torch.no_grad():xp=purifier(xa).clamp(0,1)
            for role,values in [('adversarial',xa),('purified',xp)]:
                for sid,value in zip(ids,values.cpu()):
                    relative=Path(sid).with_suffix('.npy').as_posix()
                    path=destination/role/relative
                    path.parent.mkdir(parents=True,exist_ok=True)
                    np.save(path,value.numpy(),allow_pickle=False)
                    records[role].append({'sample_id':sid,'split':split,'output':relative,'sha256':file_hash(path)})
            run.log(split=split,generated=len(records['adversarial']))
    result={}
    for role,items in records.items():
        path=destination/role
        atomic_json(path/'manifest.json',{'format':'advpur_references_v1','profile':config['profile'],
                    'source_manifest_sha256':manifest_hash,'recipe':recipe,'role':role,'records':items})
        result[role]=str(path)
    run.record('expert_data',result)
    return result
