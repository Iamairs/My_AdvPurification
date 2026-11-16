"""Durable single-GPU experiment queue. Completed jobs are evidence-audited."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import ROOT, load_config, resolve_path
from .suite_audit import audit_training, audit_evaluation
from .suite_process import controller_lock, keep_system_awake, process_token, same_live_process

REQUIRED_MODELS={'released_at_train16','released_tr_train16','released_at_train8','released_tr_train8',
                 'paper_objective_at_train16','paper_objective_tr_train16'}


def load_plan(path):
    plan=yaml.safe_load(resolve_path(path).read_text(encoding='utf-8'))
    models=plan['models']; ids=[m['id'] for m in models]
    if set(ids)!=REQUIRED_MODELS or len(ids)!=6 or any(not re.fullmatch(r'[\w.-]+',name) for name in ids):
        raise ValueError('Full suite must retain all six confirmed model variants')
    expected_stages=['clean','pgd8','aa_rand8']
    if plan['scope'].get('include_square',False):
        expected_stages.append('square8')
    if plan['evaluation_batches']!=[64,1] or plan['evaluation_stages']!=expected_stages:
        raise ValueError('Full suite requires clean/PGD/AA at batch64 and batch1')
    reference=load_config(plan['reference_config'])
    if not plan['scope'].get('include_square',False) and any(
            case.get('attacks_to_run')==['square'] for case in reference['attacks']):
        raise ValueError('Square is disabled in this suite, including its reference baseline')
    if plan['scope']['test_count']!=2425 or plan['scope']['training_epochs']!=100 or not plan['scope']['preserve_bn']:
        raise ValueError('Full suite cannot substitute a reduced/smoke experiment')
    if plan['scope'].get('evaluation_arithmetic')!='strict_fp32':
        raise ValueError('Full suite fixes strict FP32 deterministic evaluation arithmetic')
    for model in models:
        cfg=load_config(model['config'])
        if cfg['method']!='sgcif_vae' or cfg['profile']!='benchmark' or any(v is not None for v in cfg['limits'].values()):
            raise ValueError('Full suite requires formal complete-data SGCIF configurations')
        name=model['id'];objective=cfg['sgcif_vae']['objective_settings']
        expected_variant='tr' if '_tr_' in name else 'at'
        expected_objective='paper_objective' if name.startswith('paper_') else 'released'
        expected_epsilon=(8 if name.endswith('train8') else 16)/255
        if (objective['variant']!=expected_variant or objective['objective']!=expected_objective or
                cfg['sgcif_training']['attack']['epsilon']!=expected_epsilon):
            raise ValueError('Model identifier does not match its actual variant/objective/training budget')
        if bool(model.get('source_protocol'))!=(name in {'released_at_train16','released_tr_train16'}):
            raise ValueError('Released main AT/TR source-protocol checks must be retained')
    return plan


def source_identity():
    files={str(p.relative_to(ROOT)):file_hash(p) for d in ('src','scripts') for p in (ROOT/d).rglob('*.py')}
    files['run.py']=file_hash(ROOT/'run.py')
    return json_hash(files)


class Suite:
    def __init__(self, plan_path, state_path, device='cuda:0'):
        self.plan=load_plan(plan_path); self.plan_path=resolve_path(plan_path)
        self.configs={m['id']:load_config(m['config']) for m in self.plan['models']}
        self.path=resolve_path(state_path); self.root=self.path.parent; self.device=device
        output=resolve_path(next(iter(self.configs.values()))['paths']['outputs'])/'sgcif_vae'
        if not self.path.is_relative_to(output):
            raise ValueError('Suite state must stay in the method outputs directory')
        signature=json_hash({'plan':self.plan,'configs':self.configs,'device':device})
        if self.path.is_file():
            self.state=json.loads(self.path.read_text(encoding='utf-8'))
            if self.state['plan_signature']!=signature:
                raise ValueError('Existing suite plan/config/device changed; do not overwrite its evidence')
        else:
            self.state={'format':'sgcif_vae_suite_v1','plan_signature':signature,'plan':str(self.plan_path),
                        'created_at':datetime.now().astimezone().isoformat(),'status':'pending',
                        'source_sha256':source_identity(),'models':{},'jobs':{}}

    def save(self):
        self.state['updated_at']=datetime.now().astimezone().isoformat()
        atomic_json(self.path,self.state)

    def adopt(self, model, directory, pid=None):
        if model not in self.configs: raise ValueError('Unknown adopted model')
        directory=resolve_path(directory)
        saved=self.state['models'].setdefault(model,{})
        if saved.get('training_run') and saved['training_run']!=str(directory):
            raise ValueError('Cannot silently replace an adopted training run')
        saved['training_run']=str(directory)
        if pid:
            token=process_token(pid)
            if not token and json.loads((directory/'metadata.json').read_text(encoding='utf-8'))['status']!='completed':
                raise ValueError('Adopted training PID is not live; inspect terminal state instead of restarting')
            saved['training_process']=token
        self.save()

    def adopt_evaluation(self, job, directory):
        from .suite_report import required_jobs
        if job not in required_jobs(self.plan) or not any('__'+s+'_b' in job for s in self.plan['evaluation_stages']):
            raise ValueError('Unknown evaluation adoption; do not change the full-suite scope')
        record=self.state['jobs'].setdefault(job,{})
        record['adopted_run']=str(resolve_path(directory))
        self.save()

    def _freeze(self):
        if source_identity()!=self.state['source_sha256']:
            raise ValueError('Source changed during suite execution; audit before resuming with different code')

    def _discover(self, attempt):
        if not attempt.get('run'):
            path=Path(attempt['console'])
            if path.is_file():
                for line in path.read_text(encoding='utf-8').splitlines():
                    if line.startswith('RUN_DIR='):
                        attempt['run']=line.split('=',1)[1];break

    def _child(self, job_id, command):
        self._freeze()
        job=self.state['jobs'].setdefault(job_id,{})
        attempts=job.setdefault('attempts',[])
        attempt=attempts[-1] if attempts else None
        if attempt and attempt.get('process') and same_live_process(attempt['process']):
            job['status']='running';self.state['current_job']=job_id;self.save()
            while same_live_process(attempt['process']):
                self._discover(attempt);self.save();time.sleep(10)
            self._discover(attempt);attempt['observed_terminal']=True;self.save()
            return attempt
        # A terminal attempt with useful journals is resumed only after its live
        # process identity has been checked. A timeout never enters this branch.
        command=list(command)
        if attempt:
            self._discover(attempt)
            is_evaluation=(str(ROOT/'run.py') in command and command[command.index(str(ROOT/'run.py'))+1]=='evaluate')
            if attempt.get('run') and is_evaluation:
                command+=['--set','evaluation.resume_from='+attempt['run']]
        if shutil.disk_usage(self.root if self.root.exists() else ROOT).free<2*1024**3:
            raise RuntimeError('Less than 2GiB free; refusing to risk incomplete weights/artifacts')
        directory=self.root/'jobs'/job_id;directory.mkdir(parents=True,exist_ok=True)
        console=directory/f'attempt_{len(attempts)+1:03d}.log'
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0
        env=dict(os.environ);env['PYTHONUNBUFFERED']='1'
        with console.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env,creationflags=creationflags)
            attempt={'command':command,'console':str(console),'process':process_token(child.pid),
                     'started_at':datetime.now().astimezone().isoformat()}
            attempts.append(attempt);job['status']='running';self.state['current_job']=job_id;self.save()
            while child.poll() is None:
                self._discover(attempt);self.save();time.sleep(10)
            attempt['exit_code']=child.returncode;attempt['observed_terminal']=True
        self._discover(attempt);self.save()
        if attempt['exit_code']!=0:
            raise RuntimeError(f'{job_id} failed; inspect {console}')
        return attempt

    def training(self, model):
        name=model['id'];job_id=name+'__train';cfg=self.configs[name]
        job=self.state['jobs'].setdefault(job_id,{})
        record=self.state['models'].setdefault(name,{})
        if record.get('training_run'):
            run=Path(record['training_run'])
            token=record.get('training_process')
            meta=json.loads((run/'metadata.json').read_text(encoding='utf-8'))
            if token and same_live_process(token):
                job['status']='waiting_for_live_training';self.state['current_job']=job_id;self.save()
                while same_live_process(token): self.save();time.sleep(10)
            elif meta['status']!='completed':
                raise RuntimeError('Adopted training is incomplete and its process is terminal/unverified; inspect and resume its last checkpoint explicitly')
        else:
            command=[sys.executable,'-X','utf8',str(ROOT/'run.py'),'train_sgcif','--config',model['config'],'--set','device='+self.device]
            previous=job.get('attempts',[])
            previous=previous[-1] if previous else None
            if previous:
                self._discover(previous)
            if previous and previous.get('run') and not same_live_process(previous.get('process')):
                run=Path(previous['run'])
                old=json.loads((run/'metadata.json').read_text(encoding='utf-8'))
                if old['status']=='completed':
                    record['training_run']=str(run)
                else:
                    last=run/'checkpoints/last.pt'
                    if not last.is_file(): raise RuntimeError('Terminal training has no complete epoch checkpoint; inspect before restarting')
                    command+=['--set','sgcif_training.resume='+str(last)]
            if not record.get('training_run'):
                attempt=self._child(job_id,command)
                run=Path(attempt['run']);record['training_run']=str(run)
        proof=audit_training(run,cfg)
        if record.get('training_audit') and record['training_audit']['checkpoint_sha256']!=proof['checkpoint_sha256']:
            raise ValueError('Previously audited selected weights changed')
        record['training_audit']=proof;job.update(status='completed',audit=proof)
        self.save()

    def validation(self, model, batch):
        name=model['id'];job_id=f'{name}__cache_b{batch}'
        job=self.state['jobs'].setdefault(job_id,{})
        output=self.root/'cache_validation'/f'{name}_b{batch}.json'
        checkpoint=self.state['models'][name]['training_audit']['checkpoint']
        if job.get('status')=='completed' and job.get('sha256')!=file_hash(output):
            raise ValueError('Previously audited numerical validation report changed')
        if job.get('status')!='completed':
            command=[sys.executable,'-X','utf8',str(ROOT/'scripts/sgcif_vae/validate_attack_cache.py'),
                     '--config',model['config'],'--checkpoint',checkpoint,'--batch-size',str(batch),
                     '--device',self.device,'--output',str(output)]
            command+=['--arithmetic',self.plan['scope']['evaluation_arithmetic']]
            self._child(job_id,command)
        report=json.loads(output.read_text(encoding='utf-8'))
        if (not report['passed'] or not report.get('source_valid') or not report.get('validation_complete') or
                report.get('tested_class_indices')!=list(range(10)) or
                report['checkpoint_sha256']!=self.state['models'][name]['training_audit']['checkpoint_sha256'] or
                report['cache_source_sha256']!=file_hash(ROOT/'src/advpur/methods/sgcif_vae/attack_cache.py')):
            raise ValueError('Numerical cache validation is missing or stale')
        job.update(status='completed',report=str(output),sha256=file_hash(output));self.save()
        return output,report

    def evaluation(self, model, stage, batch):
        if stage=='square8' and not self.plan['scope'].get('include_square',False):
            raise ValueError('Square is disabled by the experiment scope')
        name=model['id'];job_id=f'{name}__{stage}_b{batch}'
        job=self.state['jobs'].setdefault(job_id,{})
        checkpoint=self.state['models'][name]['training_audit']['checkpoint']
        overlays={'clean':'configs/sgcif_vae/eval_clean.yaml','pgd8':'configs/sgcif_vae/eval_pgd8.yaml',
                  'aa_rand8':'configs/sgcif_vae/eval_aa_optimized.yaml','square8':'configs/sgcif_vae/eval_square_optimized.yaml',
                  'source':'configs/sgcif_vae/released_eval.yaml'}
        sets=['sgcif_vae.checkpoint='+checkpoint,'device='+self.device,'evaluation.batch_size='+str(batch),
              'evaluation.arithmetic='+self.plan['scope']['evaluation_arithmetic']]
        if stage in {'aa_rand8','square8'}:
            path,report=self.validation(model,batch)
            sets+=['sgcif_vae.attack_optimization.validation_report='+str(path),
                   'sgcif_vae.attack_optimization.encoded_companions='+str(report['encoded_companions_valid']).lower(),
                   'sgcif_vae.attack_optimization.deterministic_vjp='+str(stage=='aa_rand8' and report['deterministic_vjp_valid']).lower()]
            if not report['encoded_companions_valid'] and not (stage=='aa_rand8' and report['deterministic_vjp_valid']):
                sets+=['reproduction.attack_execution=original_full_source_validated_fallback']
        cfg=load_config(model['config'],sets,overlays=[overlays[stage]])
        if stage!='source' and any(c['norm']!='linf' or c['epsilon']!=self.plan['scope']['primary_epsilon'] for c in cfg['attacks']):
            raise ValueError('Uniform comparison threat must remain Linf 8/255')
        if stage=='pgd8' and (len(cfg['attacks'])!=2 or {c['loss'] for c in cfg['attacks']}!={'ce','margin'} or
                any((c['steps'],c['restarts'],c['eot'],c['step_size'])!=(100,2,1,2/255) for c in cfg['attacks'])):
            raise ValueError('Full PGD protocol was reduced or changed')
        if stage=='aa_rand8' and any((c['version'],c['iterations'],c['eot'],c['restarts'])!=('rand',100,20,1) for c in cfg['attacks']):
            raise ValueError('Full randomized AA protocol was reduced or changed')
        if stage=='square8' and any(c.get('attacks_to_run')!=['square'] or c['queries']!=5000 for c in cfg['attacks']):
            raise ValueError('Full Square query protocol was reduced or changed')
        if job.get('status')=='completed': run=job['audit']['run']
        elif job.get('adopted_run'): run=job['adopted_run']
        else:
            command=[sys.executable,'-X','utf8',str(ROOT/'run.py'),'evaluate','--config',model['config'],'--overlay',overlays[stage]]
            for setting in sets: command+=['--set',setting]
            run=self._child(job_id,command)['run']
        proof=audit_evaluation(run,cfg,batch_size=batch,expected_cases=cfg['attacks'],
                               checkpoint_sha256=self.state['models'][name]['training_audit']['checkpoint_sha256'])
        old=job.get('audit')
        if old and any(old[key]!=proof[key] for key in ('metadata_sha256','per_sample_sha256','tensor_artifacts')):
            raise ValueError('Previously audited evaluation artifacts changed')
        job.update(status='completed',audit=proof);self.save()

    def reference(self):
        job_id='reference_undefended';job=self.state['jobs'].setdefault(job_id,{})
        path=self.plan['reference_config'];batch=self.plan['reference_batch']
        cfg=load_config(path,['device='+self.device,'evaluation.batch_size='+str(batch),
                              'evaluation.arithmetic='+self.plan['scope']['evaluation_arithmetic']])
        if job.get('status')=='completed': run=job['audit']['run']
        else:
            command=[sys.executable,'-X','utf8',str(ROOT/'run.py'),'evaluate','--config',path,
                     '--set','device='+self.device,'--set','evaluation.batch_size='+str(batch),
                     '--set','evaluation.arithmetic='+self.plan['scope']['evaluation_arithmetic']]
            run=self._child(job_id,command)['run']
        baseline_sha=file_hash(resolve_path(cfg['classifier']['checkpoint']))
        if baseline_sha!=cfg['resources']['classifier_sha256']:
            raise ValueError('The fixed undefended reference classifier changed')
        proof=audit_evaluation(run,cfg,batch_size=batch,expected_cases=cfg['attacks'],checkpoint_sha256=baseline_sha)
        job.update(status='completed',audit=proof);self.save()

    def diagnostic(self,model):
        name=model['id'];job_id=name+'__discrete_gradient_audit'
        job=self.state['jobs'].setdefault(job_id,{})
        output=self.root/'diagnostics'/f'{name}.json'
        checkpoint=self.state['models'][name]['training_audit']['checkpoint']
        if job.get('status')!='completed':
            command=[sys.executable,'-X','utf8',str(ROOT/'scripts/sgcif_vae/audit_discrete_gradients.py'),
                     '--config',model['config'],'--checkpoint',checkpoint,'--output',str(output)]
            self._child(job_id,command)
        report=json.loads(output.read_text(encoding='utf-8'))
        if not report.get('passed') or report.get('count')!=10 or report['checkpoint_sha256']!=self.state['models'][name]['training_audit']['checkpoint_sha256']:
            raise ValueError('Missing full per-class discrete-gradient diagnostic')
        job.update(status='completed',report=str(output),sha256=file_hash(output));self.save()

    def consistency(self):
        from .source import provenance
        job_id='source_consistency';job=self.state['jobs'].setdefault(job_id,{})
        output=self.root/'source_consistency.json'
        if job.get('status')!='completed':
            self._child(job_id,[sys.executable,'-X','utf8',str(ROOT/'scripts/sgcif_vae/check_consistency.py'),'--output',str(output)])
        report=json.loads(output.read_text(encoding='utf-8'))
        if (not report.get('passed') or report['model']!={'d':128,'z':2048,'parameters':37083500} or report['source']!=provenance() or
                any(report['eval_tensor_max_abs_differences']) or report['input_gradient_max_abs_difference']!=0 or
                any(report['losses'][v][k]!=0 for v in ('at','tr') for k in ('total_max_abs_difference','fc21_gradient_max_abs_difference'))):
            raise ValueError('Full-size original-source consistency proof missing')
        job.update(status='completed',report=str(output),sha256=file_hash(output));self.save()

    def execute(self):
        with controller_lock(self.root/'controller.lock'),keep_system_awake():
            self._freeze()
            if self.state.get('error'):
                self.state.setdefault('error_history',[]).append({'job':self.state.get('current_job'),
                    'error':self.state.pop('error'),'restarted_at':datetime.now().astimezone().isoformat()})
            self.state['controller_process']=process_token(os.getpid());self.state['status']='running';self.save()
            try:
                # Finish/adopt the active main training before launching another GPU job.
                for model in self.plan['models'][:2]: self.training(model)
                self.consistency()
                for model in self.plan['models']:
                    if model not in self.plan['models'][:2]: self.training(model)
                    for batch in self.plan['evaluation_batches']:
                        for stage in self.plan['evaluation_stages']: self.evaluation(model,stage,batch)
                    if model.get('source_protocol'):
                        self.evaluation(model,'source',64)
                        self.diagnostic(model)
                self.reference()
                # Final completion is not inferred from the queue labels. Read all
                # current checkpoints, manifests, CSV rows and adversarial tensors.
                self._freeze()
                for model in self.plan['models']:
                    self.training(model)
                    for batch in self.plan['evaluation_batches']:
                        for stage in self.plan['evaluation_stages']: self.evaluation(model,stage,batch)
                    if model.get('source_protocol'):
                        self.evaluation(model,'source',64);self.diagnostic(model)
                self.consistency();self.reference()
                from .suite_report import write_report,required_jobs
                if any(self.state['jobs'].get(j,{}).get('status')!='completed' for j in required_jobs(self.plan)):
                    raise ValueError('Full experiment coverage is not proven')
                self.state['status']='experiments_audited_report_pending';self.save()
                report=write_report(self.state,self.plan,self.root/'report')
                if not report['complete'] or report['condition_rows']!=12:
                    raise ValueError('Final report lacks required model/batch conditions')
                self.state['report']=report;self.state['status']='completed';self.save()
            except BaseException as error:
                self.state.update(status='needs_attention',error=str(error));self.save();raise
