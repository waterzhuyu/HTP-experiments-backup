"""Frozen paired checks and preregistered gates for continuous-input controls."""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np
from .common import dump_json,revision,sha256
from .condition_shuffle import generation_error
from .h4_report import function_hash


def compare(city,task):
    root=Path('artifacts/language')
    paths={v:root/f'continuous_{city}_{task}_{v}_seed42' for v in ['quantized','residual']}
    runs={v:json.loads((p/'run.json').read_text()) for v,p in paths.items()}
    metrics={v:json.loads((p/'metrics.json').read_text()) for v,p in paths.items()}
    q,r=runs['quantized'],runs['residual'];qm,rm=metrics['quantized'],metrics['residual']
    keys=['city','seed','task','generation_fraction','base_model','corpus','train_size','val_size',
        'generation_samples','understanding_samples','epochs','accumulation_steps','learning_rate',
        'max_context','max_new_tokens','corpus_sha256','base_file_manifest_sha256','vocabulary',
        'trainable_parameters','total_parameters','generation_seed','continuous_features_sha256',
        'continuous_normalization','continuous_projector_seed','continuous_projector_parameters',
        'task_counts','task_assignment_sha256','task_class_counts','precision']
    for key in keys:
        if q[key]!=r[key]:raise ValueError('Paired configuration mismatch: '+key)
    for variant,run in runs.items():
        m=metrics[variant];p=paths[variant]
        if run['status']!='completed' or run['kind']!='continuous_input_control' or run['continuous_input']!=variant:
            raise ValueError('Completed formal paired controls required')
        if m['optimizer_steps']!=128 or m['continuous_projector_max_update']<=0:
            raise ValueError('Training budget/projector update invalid')
        if sha256(p/'continuous_projector.pt')!=m['continuous_projector_sha256']:
            raise ValueError('Projector checkpoint changed')
        if sha256(p/'adapter'/'adapter_model.safetensors')!=m['adapter_sha256']:
            raise ValueError('Adapter checkpoint changed')
    if (paths['quantized']/'task_assignment.json').read_bytes()!=(paths['residual']/'task_assignment.json').read_bytes():
        raise ValueError('Actual task assignment differs')
    a=np.load(paths['quantized']/'type_predictions.npz');b=np.load(paths['residual']/'type_predictions.npz')
    if not np.array_equal(a['targets'],b['targets']) or len(a['targets'])!=256:raise ValueError('Type evaluation targets differ')
    shared={}
    for module,fn in [('language_train','generate'),('understanding','mix_rows'),('language_model','resize_and_initialize'),
        ('language_model','attach_lora'),('continuous_input','make_projector'),('continuous_input','fit_normalization'),
        ('continuous_input','continuous_forward'),('continuous_input','continuous_nll'),('continuous_input','evaluate_continuous_type')]:
        path=f'src/hierarchical_tokenizer/{module}.py';h=function_hash(q['git_revision'],path,fn)
        if h!=function_hash(r['git_revision'],path,fn):raise ValueError('Shared implementation changed: '+fn)
        shared[fn]=h
    f1q=qm['understanding']['scores']['macro_f1'];f1r=rm['understanding']['scores']['macro_f1']
    result=dict(experiment_id=r['experiment_id'],baseline=q['experiment_id'],city=city,task=task,
        run_revisions={v:x['git_revision'] for v,x in runs.items()},analysis_git_revision=revision(False),
        type_quantized=qm['understanding'],type_residual=rm['understanding'],type_f1_delta_pp=100*(f1r-f1q),
        type_gate_passed=f1r>f1q,answer_nll={v:m['validation']['answer_token_nll'] for v,m in metrics.items()},
        shared_function_ast_hashes=shared,scope='Single-seed same-position and same-projector comparison; not token-only versus continuous architecture equivalence')
    if task=='joint':
        with open(paths['quantized']/'generated.pkl','rb') as f:ga=pickle.load(f)
        with open(paths['residual']/'generated.pkl','rb') as f:gb=pickle.load(f)
        if [x['index'] for x in ga]!=[x['index'] for x in gb]:raise ValueError('Generated trip IDs differ')
        valid=all(m['generation']['successful']==m['generation']['requested']==64 for m in metrics.values())
        eq=generation_error(qm['generation']);er=generation_error(rm['generation']);change=(er-eq)/max(eq,1e-6)
        result.update(generation_error_quantized=eq,generation_error_residual=er,generation_error_relative_increase=change,
            all64_valid=valid,generation_gate_passed=valid and change<=.03,
            generation_quantized=qm['generation'],generation_residual=rm['generation'])
    else:
        if any(m['generation'] is not None for m in metrics.values()):raise ValueError('U-only unexpectedly generated GPS')
        result.update(generation_gate_passed=None,generation_scope='Not applicable: U-only performs no GPS decoding')
    result['gate_passed']=bool(result['type_gate_passed'] and (task=='u' or result['generation_gate_passed']))
    name='paired_'+r['experiment_id'];dump_json(Path('reports/results')/(name+'.json'),result)
    text=f'# {name}\n\n预设配对gate：'+('通过' if result['gate_passed'] else '未通过')+f'。类型macro-F1 {f1q:.6f}→{f1r:.6f}（{100*(f1r-f1q):+.3f}pp）。\n\n'
    text+='U仅要求F1严格改善；Joint同时要求生成错误E增幅≤3%和64条均有效。全指标保留，不事后改门槛。相对原token-only，两臂都增加131072参数并改变输入lookup；本配对控制这些变化。\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n'
    (Path('reports')/(name+'.md')).write_text(text)
    print(json.dumps({k:result[k] for k in ['experiment_id','type_f1_delta_pp','gate_passed']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--city',choices=['chengdu','porto'],required=True);p.add_argument('--task',choices=['u','joint'],required=True)
    a=p.parse_args();compare(a.city,a.task)
