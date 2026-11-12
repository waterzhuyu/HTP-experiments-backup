"""Apply the frozen token-generation transfer gates, retaining physical failures."""
import argparse
import json
from pathlib import Path
from .common import dump_json,revision


def compare(city,suffix=''):
    root=Path('artifacts/detail_generation');names=['regression','gaussian','ar1'];runs={};metrics={}
    for name in names:
        p=root/f'detail_generate_{city}_{name}_seed42{suffix}';runs[name]=json.loads((p/'run.json').read_text());metrics[name]=json.loads((p/'metrics.json').read_text())
        if runs[name]['status']!='completed':raise ValueError('Completed head generation required')
    for name in names[1:]:
        for key in ['city','seed','sample_seed','generated_sha256','source','road_info']:
            if runs[name][key]!=runs['regression'][key]:raise ValueError('Paired input mismatch: '+key)
        for key in ['features_sha256','road_info_sha256','train_size','val_size','epochs','batch_size','learning_rate']:
            if runs[name]['head_training_run'][key]!=runs['regression']['head_training_run'][key]:raise ValueError('Head training mismatch: '+key)
        if metrics[name]['frozen_cartesian_baseline']!=metrics['regression']['frozen_cartesian_baseline']:
            raise ValueError('Frozen CPU baseline differs')
    results=[]
    for name,base in [('gaussian','regression'),('ar1','gaussian')]:
        m=metrics[name]['proposed'];b=metrics[base]['proposed'];p=m['distribution']['physical'];bp=b['distribution']['physical']
        rel=lambda x,y:(x-y)/max(abs(y),1e-9)
        values=dict(lateral=rel(m['signed_lateral_wasserstein_m'],b['signed_lateral_wasserstein_m']),
            pr=rel(p['pr_wasserstein_m'],bp['pr_wasserstein_m']),speed=rel(p['speeds_js_fixed'],bp['speeds_js_fixed']),
            stop=rel(p['max_stop_js_fixed'],bp['max_stop_js_fixed']))
        a=m['acf_absolute_error']['1'];z=b['acf_absolute_error']['1'];values['acf1']=rel(a,z) if a is not None and z is not None else None
        threshold=-.05 if name=='gaussian' else .05
        gates={k:values[k]<=threshold for k in ['lateral','pr']}
        gates.update(speed=values['speed']<=.05,stop=values['stop']<=.05,
            valid=all(metrics[x]['successful']==metrics[x]['requested']==64 for x in [name,base]))
        if name=='ar1':gates['acf1']=values['acf1'] is not None and values['acf1']<=-.05
        result=dict(experiment_id=runs[name]['experiment_id'],baseline=runs[base]['experiment_id'],
            run_revisions={x:runs[x]['git_revision'] for x in [name,base]},analysis_git_revision=revision(False),
            relative_changes=values,gates=gates,gate_passed=all(gates.values()),
            scope='Single-seed replay of same frozen LLM64 generated texts; no oracle counts or pointwise alignment; physical safeguards were fixed before replay')
        file='paired_'+result['experiment_id'];dump_json(Path('reports/results')/(file+'.json'),result)
        (Path('reports')/(file+'.md')).write_text('# '+file+'\n\n生成迁移gate：'+('通过' if result['gate_passed'] else '未通过')+'。\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n\n'+Path('docs/detail_generation_method.md').read_text())
        results.append(result)
    print(json.dumps(results,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--city',required=True,choices=['chengdu','porto']);p.add_argument('--suffix',default='')
    a=p.parse_args();compare(a.city,a.suffix)
