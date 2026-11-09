"""Exercise original SDE/AA, released teacher and offline expert routes on small data."""
from pathlib import Path
from datetime import datetime
import json
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from advpur.common.artifacts import atomic_json
from advpur.common.config import load_config


def main():
    output=ROOT/'outputs/comparisons/route_validation'/datetime.now().strftime('%Y-%m-%d')/(datetime.now().strftime('%H%M%S')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    summary={'purpose':'small integration validation only','jobs':{}}
    def job(label,task,config,changes=None,extra=None):
        command=[sys.executable,'-X','utf8','run.py',task,'--config',config]
        for key,value in (changes or {}).items():command+=['--set',key+'='+json.dumps(value)]
        command+=extra or []
        print('>>> '+label,flush=True)
        result=subprocess.run(command,cwd=ROOT,text=True,encoding='utf-8',capture_output=True)
        (output/(label+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        print(result.stdout,flush=True)
        if result.returncode:
            summary['failed_job']=label;atomic_json(output/'validation.json',summary)
            raise RuntimeError(result.stderr)
        path=Path(next(line.split('=',1)[1] for line in result.stdout.splitlines() if line.startswith('RUN_DIR=')))
        summary['jobs'][label]=str(path);atomic_json(output/'validation.json',summary)
        return path
    small={'limits.train':10,'limits.val':10,'limits.test':2,'evaluation.batch_size':1}
    attacks=load_config('configs/experiments/diffpure/smoke_sde.yaml')['attacks']
    trained=job('sde_prior','train_diffusion','configs/experiments/diffpure/smoke_sde.yaml',small)
    job('sde_evaluate','evaluate','configs/experiments/diffpure/smoke_sde.yaml',{**small,'diffusion.checkpoint':str(trained/'checkpoints/best.pt')})
    job('score_sde_evaluate','evaluate','configs/experiments/diffpure/smoke_sde_score.yaml',small)
    teacher={'type':'trans_sar','checkpoint':'checkpoints/sar_adp/pretrained/trans_sar_model.pth','input_space':'display'}
    references={}
    for purpose in ['diffusion','classifier']:
        run=job('trans_sar_'+purpose+'_references','build_references','configs/experiments/sar_adp/smoke.yaml',
                {**small,'sar_adp.reference_purpose':purpose,'sar_adp.'+purpose+'_teacher':teacher})
        references[purpose]=json.loads((run/'metadata.json').read_text(encoding='utf-8'))['artifacts']['references']['path']
    sar={**small,'sar_adp.diffusion_references':references['diffusion'],'sar_adp.classifier_references':references['classifier']}
    sp=job('sar_prior','train_diffusion','configs/experiments/sar_adp/smoke.yaml',sar)
    sc=job('sar_classifier','train_augmented_classifier','configs/experiments/sar_adp/smoke.yaml',sar)
    job('sar_full_evaluate','evaluate','configs/experiments/sar_adp/smoke.yaml',
        {**sar,'diffusion.checkpoint':str(sp/'checkpoints/best.pt'),'classifier.checkpoint':str(sc/'checkpoints/best.pt'),'attacks':attacks})
    rr=job('rrpd_prior','train_diffusion','configs/experiments/rrpd/smoke.yaml',small)
    rr_changes={**small,'diffusion.checkpoint':str(rr/'checkpoints/best.pt'),'rrpd.training_attack.steps':1,'rrpd.training_recipe':'released_staged'}
    rd=job('rrpd_offline_data','build_expert_data','configs/experiments/rrpd/smoke.yaml',rr_changes)
    paths=json.loads((rd/'metadata.json').read_text(encoding='utf-8'))['artifacts']['expert_data']
    expert_paths={}
    for role in ['adversarial','purified']:
        run=job('rrpd_'+role,'train_expert','configs/experiments/rrpd/smoke.yaml',
            {**rr_changes,'rrpd.expert_data.'+role:paths[role],'classifier_training.optimizer':'adam','classifier_training.scheduler':'none'},['--role',role])
        expert_paths['rrpd.experts.'+role]=str(run/'checkpoints/best.pt')
    job('rrpd_full_evaluate','evaluate','configs/experiments/rrpd/smoke.yaml',{**rr_changes,**expert_paths,'attacks':attacks})
    for method,configuration,checkpoint in [('diffpure','configs/experiments/diffpure/smoke_sde.yaml',trained),('sar_adp','configs/experiments/sar_adp/smoke.yaml',sp)]:
        job(method+'_module','evaluate',configuration,{**small,'diffusion.checkpoint':str(checkpoint/'checkpoints/best.pt'),
            'experiment_mode':'purification_module','attacks':attacks})
    summary['status']='completed';atomic_json(output/'validation.json',summary)
    print('VALIDATION_DIR='+str(output),flush=True)


if __name__=='__main__':main()
