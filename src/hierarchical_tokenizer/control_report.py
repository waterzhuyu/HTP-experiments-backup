"""Descriptive initialization-control comparisons with fixed-budget assertions."""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np
from .common import dump_json,revision
from .condition_shuffle import generation_error
from .h4_report import function_hash


def compare(path):
    path=Path(path);r=json.loads((path/'run.json').read_text());m=json.loads((path/'metrics.json').read_text())
    if r['status']!='completed' or r['kind']!='llm_initialization_control':raise ValueError('Completed formal initialization control required')
    city=r['city'];task=r['task'];name=r['experiment_id']
    baseline=Path('artifacts/language')/(f'sft_{city}_road_seed42' if task=='g' else f'h4_type_{city}_u_seed42')
    b=json.loads((baseline/'run.json').read_text());bm=json.loads((baseline/'metrics.json').read_text())
    for key in ['city','seed','base_model','corpus','train_size','val_size','generation_samples','epochs','accumulation_steps','learning_rate','max_context','max_new_tokens',
                'corpus_sha256','base_file_manifest_sha256','trainable_parameters','total_parameters','vocabulary','generation_seed']:
        if r[key]!=b[key]:raise ValueError('Control mismatch: '+key)
    if b.get('task','g')!=task:raise ValueError('Task differs')
    if task=='u' and r['task_assignment_sha256']!=b['task_assignment_sha256']:raise ValueError('U assignments differ')
    if json.loads((path/'task_assignment.json').read_text())!=[task]*r['train_size']:raise ValueError('Not a single-task control')
    if r.get('understanding_samples',0)!=b.get('understanding_samples',0):raise ValueError('U evaluation counts differ')
    if m['optimizer_steps']!=bm['optimizer_steps'] or m['optimizer_steps']!=128:raise ValueError('Update budget differs')
    variant='random_base' if r.get('base_init')=='random' else 'projected_patterns'
    if variant=='random_base' and r.get('token_init','random')!='random':raise ValueError('Multiple variables changed')
    if variant=='projected_patterns' and (r.get('base_init','pretrained')!='pretrained' or r.get('token_init')!='code_projection'):
        raise ValueError('Unexpected variant')
    result=dict(analysis_git_revision=revision(False),experiment_id=name,baseline=baseline.name,
        run_revisions=dict(control=r['git_revision'],baseline=b['git_revision']),task=task,variant=variant,
        answer_nll=dict(control=m['validation']['answer_token_nll'],baseline=bm['validation']['answer_token_nll']),
        interpretation='Single-seed same LoRA/new-row adaptation budget; random base frozen, not full-parameter scratch training; no post-hoc quality gate')
    checks=[('language_model','resize_and_initialize'),('language_model','attach_lora'),('language_model','chat_prompt_ids'),
            ('language_train','generate'),('language_train','nll'),('language_train','prepare_rows')]
    if task=='u':checks.extend([('understanding','type_prompt'),('understanding','prepare_type_rows'),('understanding','evaluate_type')])
    hashes={}
    for module,fn in checks:
        source=f'src/hierarchical_tokenizer/{module}.py';a=function_hash(r['git_revision'],source,fn)
        if a!=function_hash(b['git_revision'],source,fn):raise ValueError('Shared function differs: '+fn)
        hashes[fn]=a
    result['shared_function_ast_hashes']=hashes
    if task=='g':
        with open(path/'generated.pkl','rb') as f:actual=pickle.load(f)
        with open(baseline/'generated.pkl','rb') as f:reference=pickle.load(f)
        if [v['index'] for v in actual]!=[v['index'] for v in reference]:raise ValueError('G trip IDs differ')
        g=m['generation'];bg=bm['generation']
        if g['successful']!=bg['successful'] or g['successful']!=64:raise ValueError('G comparisons require all64 valid')
        e=generation_error(g);be=generation_error(bg)
        result.update(generation_error_control=e,generation_error_baseline=be,generation_error_relative_increase=(e-be)/max(be,1e-6),
            htp8_control=g['distribution_metrics']['htp8'],htp8_baseline=bg['distribution_metrics']['htp8'],
            physical_control=g['distribution_metrics']['physical'],physical_baseline=bg['distribution_metrics']['physical'],
            tokens_control=g['mean_generated_tokens'],tokens_baseline=bg['mean_generated_tokens'],
            seconds_control=g['mean_generation_seconds'],seconds_baseline=bg['mean_generation_seconds'])
    else:
        a=np.load(path/'type_predictions.npz');z=np.load(baseline/'type_predictions.npz')
        if not np.array_equal(a['targets'],z['targets']):raise ValueError('Type targets differ')
        u=m['understanding'];bu=bm['understanding']
        result.update(type_control=u,type_baseline=bu,type_f1_delta_pp=100*(u['scores']['macro_f1']-bu['scores']['macro_f1']))
    dump_json(Path('reports/results')/('paired_'+name+'.json'),result)
    text=f"# 初始化对照配对：{name}\n\n```json\n{json.dumps(result,ensure_ascii=False,indent=2)}\n```\n\n所有原始指标与完整方法见同名run报告；没有事后质量gate。原baseline、task、trip总体、配置、128步与参数数已逐项核对。随机base控制仅为相同冻结底座LoRA适应预算，不代表充分训练的随机Transformer；投影只覆盖480个pattern新词行。\n"
    (Path('reports')/('paired_'+name+'.md')).write_text(text)
    print(json.dumps({k:v for k,v in result.items() if k in ['experiment_id','task','variant','generation_error_relative_increase','type_f1_delta_pp']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);compare(p.parse_args().run)
