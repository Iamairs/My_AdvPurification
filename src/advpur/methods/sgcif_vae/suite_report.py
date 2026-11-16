"""Per-condition tables and standalone scientific figures from audited evidence."""
import csv
import json
from pathlib import Path

from ...common.artifacts import atomic_json, file_hash


def required_jobs(plan):
    jobs={'source_consistency','reference_undefended'}
    for model in plan['models']:
        name=model['id'];jobs.add(name+'__train')
        for batch in plan['evaluation_batches']:
            jobs.add(f'{name}__cache_b{batch}')
            for stage in plan['evaluation_stages']: jobs.add(f'{name}__{stage}_b{batch}')
        if model.get('source_protocol'):
            jobs|={name+'__source_b64',name+'__discrete_gradient_audit'}
    return jobs


def _csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_report(state,plan,directory,*,require_complete=True):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    required=required_jobs(plan)
    missing=[j for j in sorted(required) if state['jobs'].get(j,{}).get('status')!='completed']
    if require_complete and missing:
        raise ValueError('Full experiment report still lacks: '+', '.join(missing))
    rows=[];per_class=[]
    attack_columns=[('pgd_ce','pgd8','pgd_ce_joint8_correct','PGD-CE'),
                    ('pgd_margin','pgd8','pgd_margin_joint8_correct','PGD-margin'),
                    ('aa_rand','aa_rand8','aa_rand_fixed_cohort8_correct','AA rand')]
    if 'square8' in plan['evaluation_stages']:
        attack_columns.append(('square','square8','square_fixed_cohort8_correct','Square'))
    for model in plan['models']:
        name=model['id']
        for batch in plan['evaluation_batches']:
            jobs={stage:state['jobs'].get(f'{name}__{stage}_b{batch}',{}) for stage in plan['evaluation_stages']}
            if any(j.get('status')!='completed' for j in jobs.values()): continue
            stages={key:_csv(Path(job['audit']['run'])/'metrics/per_sample.csv') for key,job in jobs.items()}
            base=stages['clean'];ids=[r['sample_id'] for r in base]
            for stage,samples in stages.items():
                if [r['sample_id'] for r in samples]!=ids or [r['clean_prediction'] for r in samples]!=[r['clean_prediction'] for r in base]:
                    raise ValueError('Conditions differ across stages; cannot merge empirical unions')
            correct={key:[int(r[column]) for r in stages[stage]] for key,stage,column,_ in attack_columns}
            union=[int(r['clean_correct']) & int(all(values[i] for values in correct.values())) for i,r in enumerate(base)]
            clean=[int(r['clean_correct']) for r in base];clean_count=sum(clean)
            row={'model':name,'batch_size':batch,'count':len(base),
                 'clean_accuracy':clean_count/len(base),
                 **{key+'_accuracy':sum(a & b for a,b in zip(clean,values))/len(values) for key,values in correct.items()},
                 **{key+'_adversarial_accuracy':sum(values)/len(values) for key,values in correct.items()},
                 **{key+'_asr_on_clean':sum(a & (1-b) for a,b in zip(clean,values))/clean_count if clean_count else None for key,values in correct.items()},
                 'empirical_union_accuracy':sum(union)/len(union),
                 'checkpoint_sha256':state['models'][name]['training_audit']['checkpoint_sha256']}
            rows.append(row)
            classes=jobs['clean']['audit']['summary']['classes']
            for label,cls in enumerate(classes):
                selected=[i for i,r in enumerate(base) if int(r['label'])==label]
                per_class.append({'model':name,'batch_size':batch,'class':cls,'count':len(selected),
                    'clean_accuracy':sum(int(base[i]['clean_correct']) for i in selected)/len(selected),
                    **{key+'_accuracy':sum(clean[i] & values[i] for i in selected)/len(selected) for key,values in correct.items()},
                    **{key+'_adversarial_accuracy':sum(values[i] for i in selected)/len(selected) for key,values in correct.items()},
                    **{key+'_asr_on_clean':sum(clean[i] & (1-values[i]) for i in selected)/sum(clean[i] for i in selected)
                       if sum(clean[i] for i in selected) else None for key,values in correct.items()},
                    'empirical_union_accuracy':sum(union[i] for i in selected)/len(selected)})
    for filename,data in (('results.csv',rows),('per_class.csv',per_class)):
        if data:
            with (directory/filename).open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    lines=['# SGCIF-VAE完整实验报告','',
           '**状态：'+('完整实验及证据检查通过。' if not missing else '尚未完成，不得作为完整实验结论。')+'**','',
           '数据：固定MSTAR v3 sqrt，train/val/test=2334/413/2425；单通道128×128显示域[0,1]。',
           '训练：原尺寸d128/z2048、配套ResNet-18从头联合训练、原BN、batch64、100轮、seed666；以独立val选best。',
           '发布损失为主，train8单列；paper_objective是保留KL归约假设的论文目标解释版，不等于作者精确训练图。','',
           '本表统一采用严格FP32与确定性CUDA算子：禁用TF32，cuDNN deterministic，确定性算法和固定CUBLAS工作区；各运行记录实际数值设置。此前默认GPU数值设置的阶段结果单独保留，不混入本表。训练保持原发布配置。','',
           '统一攻击：L∞=8/255，PGD-CE/margin各100步、2次重启、步长2/255；eval取mu，PGD EOT=1。',
           '官方AA rand为APGD-CE/DLR、100步、EOT20、1次重启。'+('另外单列官方Square-only、5000查询的无梯度检查。' if 'square8' in plan['evaluation_stages'] else '')+'等价缓存仅在当前权重/设备/代码数值核验通过后启用；不修改逻辑攻击预算。',
           'batch64 PGD保留完整批候选；AA逐图固定其余干净陪同样本，最终决策使用未经缓存改写的原完整模型。batch1单列补充。',
           '并集包含干净错误与各攻击结果，batch64并集跨上述已声明的攻击条件；它不是认证鲁棒率，也不能与不同条件的历史结果直接合表。','']
    lines+=['各攻击列均按“干净正确且攻击后正确”统计，避免把攻击恰好修正原误分类计成鲁棒性。原始攻击后准确率与仅在干净正确样本上计算的ASR另外保存在results.csv；ASR分母为零时记为空值。','']
    for batch in plan['evaluation_batches']:
        labels=['模型','干净',*[label for _,_,_,label in attack_columns],'经验并集']
        lines += [f'## batch{batch}结果','', '| '+' | '.join(labels)+' |', '|---|'+'---:|'*(len(labels)-1)]
        for row in rows:
            if row['batch_size']==batch:
                values=[row[k]*100 for k in ('clean_accuracy',*[key+'_accuracy' for key,_,_,_ in attack_columns],'empirical_union_accuracy')]
                lines.append('| '+row['model']+' | '+' | '.join(f'{value:.4f}%' for value in values)+' |')
        lines.append('')
    lines+=['## 来源口径与无防御参考','']
    for key,job in state['jobs'].items():
        if job.get('status')=='completed' and (key.endswith('__source_b64') or key=='reference_undefended'):
            s=job['audit']['summary']
            text=', '.join(f'{name}={item["accuracy"]*100:.4f}%' for name,item in s['attacks'].items())
            lines.append(f'- {key}：clean={s["clean_accuracy"]*100:.4f}%；{text}。')
    lines+=['','来源PGD16/32与统一8/255表分开。无防御为已有独立ResNet-18；SGCIF为配套分类器完整系统，不冒充固定分类器模块对比。','',
            '## 梯度与数值审计','',
            '完整尺寸原源码一致性检查、每权重/设备的缓存前向与输入梯度报告，均在suite状态文件中保存路径与摘要。',
            'Top-k/图选择的有限差分诊断每类固定一个样本，以batch1 FP64检查分支数值；这些是诊断，不是缩小的正式攻击实验。',
            '离散分支变化时，有限差分不必等于当前分支的自动微分。PGD/AA经验结果不证明已排除所有梯度遮蔽或未知自适应攻击。','',
            '## 权重与运行来源','']
    for model in plan['models']:
        name=model['id'];proof=state['models'].get(name,{}).get('training_audit')
        if proof: lines.append(f'- {name}：best epoch={proof["best_epoch"]}；SHA256=`{proof["checkpoint_sha256"]}`；run=`{proof["run"]}`。')
    lines+=['','逐样本、对抗张量、实际批次及预算证据在各运行目录中保留；本报告不替代原始证据。',
            '训练与缓存优化诊断、完整攻击耗时/显存和来源摘要详见state.json中的逐任务审计记录。','']
    if missing: lines+=['## 未完成任务','',*['- '+job for job in missing],'']
    figures=[]
    training=[]
    for model in plan['models']:
        proof=state['models'].get(model['id'],{}).get('training_audit')
        if proof:
            path=Path(proof['run'])/'logs/metrics.jsonl'
            records=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            training.append((model['id'],records))
    if training or rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if training:
            fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
            for name,records in training:
                epoch=[r['epoch'] for r in records]
                for ax,key,title in zip(axes.flat,('train_accuracy','validation_clean_accuracy','validation_pgd_accuracy','total'),
                                       ('Training accuracy','Validation clean accuracy','Validation PGD-10 accuracy','Total loss (objective-dependent)')):
                    ax.plot(epoch,[r[key] for r in records],label=name,linewidth=1)
                    ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2)
                    if key=='total':ax.set_yscale('log')
                    else:ax.set_ylim(0,1.03)
            axes[0,0].legend(fontsize=6)
            fig.suptitle('SGCIF-VAE / MSTAR v3 / Training diagnostics (not test robustness)')
            for suffix in ('png','pdf'):
                path=directory/f'training_curves.{suffix}';fig.savefig(path,dpi=180);figures.append(path)
            plt.close(fig)
            lines+=['## 训练诊断图','','![训练曲线](training_curves.png)','']
        if rows:
            fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
            metrics=('clean_accuracy',*[key+'_accuracy' for key,_,_,_ in attack_columns],'empirical_union_accuracy')
            for ax,batch in zip(axes,plan['evaluation_batches']):
                selected=[r for r in rows if r['batch_size']==batch]
                for j,key in enumerate(metrics):
                    ax.bar([i+(j-(len(metrics)-1)/2)*.13 for i in range(len(selected))],[r[key]*100 for r in selected],width=.12,label=key.removesuffix('_accuracy'))
                ax.set_xticks(range(len(selected)),[r['model'] for r in selected],rotation=10,fontsize=7)
                ax.set_ylim(0,103);ax.set_ylabel('Accuracy (%)');ax.set_title(f'Batch {batch} / Linf 8/255');ax.grid(axis='y',alpha=.2)
            axes[0].legend(ncol=5,fontsize=8)
            for suffix in ('png','pdf'):
                path=directory/f'test_results.{suffix}';fig.savefig(path,dpi=180);figures.append(path)
            plt.close(fig)
            lines+=['## 完整测试集图','','![测试结果](test_results.png)','']
    report=directory/'report.md';report.write_text('\n'.join(lines),encoding='utf-8')
    result={'complete':not missing,'missing_jobs':missing,'condition_rows':len(rows),
            'report':str(report),'report_sha256':file_hash(report),
            'figures':[{'path':str(p),'sha256':file_hash(p)} for p in figures]}
    atomic_json(directory/'report_manifest.json',result)
    return result
