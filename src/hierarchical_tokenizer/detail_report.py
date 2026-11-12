"""Predeclared local-detail distribution and autocorrelation screening gates."""
import json
from pathlib import Path
from .common import dump_json,revision


def relative_change(new,old):return (new-old)/max(abs(old),1e-9)


def compare(city):
    root=Path('artifacts/detail');names={h:f'detail_{city}_{h}_seed42' for h in ['regression','gaussian','ar1']}
    runs={h:json.loads((root/n/'run.json').read_text()) for h,n in names.items()}
    metrics={h:json.loads((root/n/'metrics.json').read_text()) for h,n in names.items()}
    for key in ['city','seed','sample_seed','features_sha256','road_info_sha256','train_size','val_size','epochs','batch_size','learning_rate']:
        if len({str(r[key]) for r in runs.values()})!=1:raise ValueError('Detail control mismatch: '+key)
    if any(r['status']!='completed' for r in runs.values()):raise ValueError('Detail run incomplete')
    if any(m['optimizer_steps']!=640 for m in metrics.values()):raise ValueError('Detail training budget differs')
    if not metrics['regression']['frozen_cartesian_baseline']==metrics['gaussian']['frozen_cartesian_baseline']==metrics['ar1']['frozen_cartesian_baseline']:
        raise ValueError('Frozen Cartesian evaluation differs')
    rows=[]
    for kind,base in [('gaussian','regression'),('ar1','gaussian')]:
        m=metrics[kind];b=metrics[base];p=m['proposed'];bp=b['proposed']
        lw=relative_change(p['signed_lateral_wasserstein_m'],bp['signed_lateral_wasserstein_m'])
        pr=relative_change(p['distribution']['physical']['pr_wasserstein_m'],bp['distribution']['physical']['pr_wasserstein_m'])
        gps=relative_change(m['mean_gps_rmse_m'],b['mean_gps_rmse_m'])
        acf=p['acf_absolute_error']['1'];bacf=bp['acf_absolute_error']['1']
        change=relative_change(acf,bacf) if acf is not None and bacf is not None else None
        gates=dict(lateral=lw<=(-.05 if kind=='gaussian' else .05),pr=pr<=(-.05 if kind=='gaussian' else .05),mean_gps=gps<=.05)
        if kind=='ar1':gates['acf1']=change is not None and change<=-.05
        row=dict(experiment_id=names[kind],baseline=names[base],run_revisions={h:runs[h]['git_revision'] for h in [kind,base]},
            lateral_wasserstein_relative_change=lw,pr_wasserstein_relative_change=pr,mean_gps_rmse_relative_change=gps,
            acf1_absolute_error_control=acf,acf1_absolute_error_baseline=bacf,acf1_error_relative_change=change,
            gates=gates,gate_passed=all(gates.values()),analysis_git_revision=revision(False),
            scope='Single-seed frozen-feature oracle-count detail diagnostic; no LLM generation claim')
        rows.append(row);dump_json(Path('reports/results')/('paired_'+names[kind]+'.json'),row)
        (Path('reports')/('paired_'+names[kind]+'.md')).write_text('# E-detail配对筛选\n\n```json\n'+json.dumps(row,ensure_ascii=False,indent=2)+'\n```\n\n'+Path('docs/detail_training_method.md').read_text())
    print(json.dumps(rows),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--city',required=True,choices=['chengdu','porto']);compare(p.parse_args().city)
