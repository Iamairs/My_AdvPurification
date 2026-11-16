import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import yaml

from advpur.common.config import ROOT,load_config
from advpur.common.data import make_dataset,dataset_fingerprint
from advpur.methods.sgcif_vae.suite import Suite,load_plan
from advpur.methods.sgcif_vae.suite_audit import audit_evaluation
from advpur.methods.sgcif_vae.suite_report import required_jobs,write_report
from advpur.methods.sgcif_vae.suite_process import process_token,same_live_process,controller_lock
from tests.helpers import make_rgb_folder


class SuiteTests(unittest.TestCase):
    def test_plan_covers_all_models_conditions_and_mandatory_attacks(self):
        plan=load_plan('configs/sgcif_vae/complete_suite.yaml')
        jobs=required_jobs(plan)
        self.assertEqual(len(jobs),60)
        self.assertFalse(any('square' in job for job in jobs))
        reference=load_config(plan['reference_config'])
        self.assertFalse(any(case.get('attacks_to_run')==['square'] for case in reference['attacks']))
        for model in plan['models']:
            for batch in (64,1):
                for stage in ('clean','pgd8','aa_rand8'):
                    self.assertIn(f'{model["id"]}__{stage}_b{batch}',jobs)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'plan.yaml'
            broken=dict(plan);broken['models']=plan['models'][:-1]
            p.write_text(yaml.safe_dump(broken),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'all six'):
                load_plan(p)
            broken=dict(plan);broken['evaluation_stages']=[*plan['evaluation_stages'],'square8']
            p.write_text(yaml.safe_dump(broken),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'clean/PGD/AA'):
                load_plan(p)
            with self.assertRaisesRegex(ValueError,'still lacks'):
                write_report({'jobs':{},'models':{}},plan,Path(temp)/'report')

    def test_live_process_identity_and_observation_errors_are_not_terminal(self):
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(3)'],creationflags=flags)
        try:
            token=process_token(child.pid)
            self.assertTrue(same_live_process(token))
            wrong=dict(token);wrong['created']='different'
            self.assertFalse(same_live_process(wrong))
            with patch('advpur.methods.sgcif_vae.suite_process.process_token',side_effect=OSError('temporary observation failure')):
                with self.assertRaises(OSError):same_live_process(token)
        finally:
            child.terminate();child.wait()
        self.assertFalse(same_live_process(token))

    def test_failed_optional_caches_keep_original_source_and_full_attack_budget(self):
        parent=ROOT/'outputs/sgcif_vae/test_driver';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            suite=Suite('configs/sgcif_vae/complete_suite.yaml',Path(temp)/'state.json')
            model=suite.plan['models'][0]
            suite.state['models'][model['id']]={'training_audit':{
                'checkpoint':str(Path(temp)/'best.pt'),'checkpoint_sha256':'fixture'}}
            result={'run':str(Path(temp)/'run'),'metadata_sha256':'fixture',
                    'per_sample_sha256':'fixture','tensor_artifacts':[]}
            with self.assertRaisesRegex(ValueError,'Square is disabled'):
                suite.evaluation(model,'square8',64)
            for stage in ('aa_rand8',):
                with patch.object(suite,'validation',return_value=(Path(temp)/'validation.json',{
                    'encoded_companions_valid':False,'deterministic_vjp_valid':False})):
                    with patch.object(suite,'_child',return_value={'run':result['run']}):
                        with patch('advpur.methods.sgcif_vae.suite.audit_evaluation',return_value=result) as audit:
                            suite.evaluation(model,stage,64)
                actual=audit.call_args.args[1]
                self.assertFalse(actual['sgcif_vae']['attack_optimization']['encoded_companions'])
                self.assertFalse(actual['sgcif_vae']['attack_optimization']['deterministic_vjp'])
                attack=actual['attacks'][0]
                self.assertEqual(attack['epsilon'],8/255)
                if stage=='aa_rand8':
                    self.assertEqual((attack['iterations'],attack['eot'],attack['restarts']),(100,20,1))
                else:
                    self.assertEqual((attack['attacks_to_run'],attack['queries']),(['square'],5000))

    def test_single_controller_lock_and_attach_do_not_spawn_duplicate_jobs(self):
        parent=ROOT/'outputs/sgcif_vae/test_driver';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            root=Path(temp).resolve();self.assertTrue(root.is_relative_to(parent.resolve()))
            with controller_lock(root/'lock'):
                with self.assertRaises(OSError):
                    with controller_lock(root/'lock'):pass
            suite=Suite('configs/sgcif_vae/complete_suite.yaml',root/'state.json')
            console=root/'existing.log'
            console.write_text('RUN_DIR='+str(root/'existing_run')+'\n',encoding='utf-8')
            flags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0
            child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(2)'],creationflags=flags)
            native_sleep=time.sleep
            try:
                suite.state['jobs']['probe']={'attempts':[{'process':process_token(child.pid),'console':str(console)}]}
                with patch('advpur.methods.sgcif_vae.suite.subprocess.Popen',side_effect=AssertionError('must not restart a live job')):
                    with patch('advpur.methods.sgcif_vae.suite.time.sleep',side_effect=lambda _:native_sleep(.02)):
                        attempt=suite._child('probe',[sys.executable,'-c','raise SystemExit(1)'])
                self.assertTrue(attempt['observed_terminal'])
                self.assertEqual(attempt['run'],str(root/'existing_run'))
            finally:
                if child.poll() is None:child.terminate()
                child.wait()

    def test_full_dataset_audit_rejects_a_completed_but_partial_sample_table(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);make_rgb_folder(root/'images')
            cfg=load_config('configs/experiments/diffpure/smoke.yaml')
            cfg.update(method='shared',profile='benchmark',allow_untrained=False)
            cfg['dataset']={'type':'imagefolder','name':'fixture','root':str(root/'images'),'version':'fixture','channels':3,'image_size':16}
            cfg['resources']={};cfg['limits']={'train':None,'val':None,'test':None}
            cfg['attacks']=[];cfg['evaluation'].update(batch_size=2,split='test')
            data=make_dataset(cfg,'test');fp=dataset_fingerprint(data)
            run=root/'run';(run/'metrics').mkdir(parents=True)
            meta={'status':'completed','profile':'benchmark','method':'shared','artifacts':{'data':fp,'models':{'classifier':{'sha256':'fixture'}}}}
            (run/'metadata.json').write_text(json.dumps(meta),encoding='utf-8')
            (run/'config.resolved.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
            summary={'count':2,'clean_correct':2,'clean_accuracy':1.,'empirical_union_accuracy':1.,'attacks':{}}
            (run/'metrics/summary.json').write_text(json.dumps(summary),encoding='utf-8')
            rows=[{'sample_id':r['output'],'label':data.class_to_idx[r['class']],
                   'clean_prediction':data.class_to_idx[r['class']],'clean_correct':1,'all_attacks_correct':1} for r in data.records]
            def write(values):
                with (run/'metrics/per_sample.csv').open('w',encoding='utf-8',newline='') as stream:
                    w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(values)
            write(rows)
            self.assertTrue(audit_evaluation(run,cfg,batch_size=2,expected_cases=[],checkpoint_sha256='fixture',test_count=2)['passed'])
            strict={**cfg,'evaluation':{**cfg['evaluation'],'arithmetic':'strict_fp32'}}
            (run/'config.resolved.yaml').write_text(yaml.safe_dump(strict),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'arithmetic evidence missing'):
                audit_evaluation(run,strict,batch_size=2,expected_cases=[],test_count=2)
            (run/'config.resolved.yaml').write_text(yaml.safe_dump(cfg),encoding='utf-8')
            write(rows[:1])
            with self.assertRaisesRegex(ValueError,'omit'):
                audit_evaluation(run,cfg,batch_size=2,expected_cases=[],test_count=2)

    def test_report_does_not_count_corrected_clean_errors_as_robustness(self):
        plan=load_plan('configs/sgcif_vae/complete_suite.yaml');name=plan['models'][0]['id']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);train=root/'train';(train/'logs').mkdir(parents=True)
            (train/'logs/metrics.jsonl').write_text(json.dumps({'epoch':1,'train_accuracy':.5,'validation_clean_accuracy':.5,'validation_pgd_accuracy':.5,'total':1.})+'\n',encoding='utf-8')
            state={'models':{name:{'training_audit':{'checkpoint_sha256':'fixture','best_epoch':1,'run':str(train)}}},'jobs':{}}
            base=[{'sample_id':'a','label':0,'clean_prediction':0,'clean_correct':1},
                  {'sample_id':'b','label':1,'clean_prediction':0,'clean_correct':0}]
            cases={'clean':{},'pgd8':{'pgd_ce_joint8_correct':[0,1],'pgd_margin_joint8_correct':[1,1]},
                   'aa_rand8':{'aa_rand_fixed_cohort8_correct':[1,1]},'square8':{'square_fixed_cohort8_correct':[1,1]}}
            for stage,fields in cases.items():
                run=root/stage;(run/'metrics').mkdir(parents=True)
                rows=[{**row,**{key:values[i] for key,values in fields.items()}} for i,row in enumerate(base)]
                with (run/'metrics/per_sample.csv').open('w',encoding='utf-8',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                state['jobs'][f'{name}__{stage}_b64']={'status':'completed','audit':{'run':str(run),'summary':{'classes':['a','b']}}}
            result=write_report(state,plan,root/'report',require_complete=False)
            self.assertFalse(result['complete'])
            with (root/'report/results.csv').open(encoding='utf-8-sig',newline='') as stream:
                row=next(csv.DictReader(stream))
            self.assertEqual(float(row['clean_accuracy']),.5)
            self.assertEqual(float(row['pgd_ce_adversarial_accuracy']),.5)
            self.assertEqual(float(row['pgd_ce_accuracy']),0.)
            self.assertEqual(float(row['pgd_ce_asr_on_clean']),1.)
            self.assertEqual(float(row['empirical_union_accuracy']),0.)
            self.assertNotIn('square_accuracy',row)
            self.assertNotIn('Square',(root/'report/report.md').read_text(encoding='utf-8'))
            self.assertFalse(any('square' in name for name in result['missing_jobs']))
