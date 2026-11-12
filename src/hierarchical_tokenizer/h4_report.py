"""Apply the preregistered type-interference gate without changing run metrics."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from .common import dump_json,revision


def generation_error(metrics):
    values=metrics['generation']['distribution_metrics']['htp8']
    return float(np.mean([1-v if k in {'G_Den','G_Pat','R_Den','R_Pat'} else v for k,v in values.items()]))


def function_hash(git,path,name):
    source=subprocess.check_output(['git','show',f'{git}:{path}'],text=True)
    node=next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    return hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()


def compare(root):
    root=Path(root);summaries=[]
    def load(path):return json.loads(path.read_text())
    for folder in sorted(root.glob('h4_type_*_joint*')):
        if not (folder/'metrics.json').exists():continue
        cfg=load(folder/'run.json')
        if cfg['kind'] not in {'h4_type_interference_pilot','h4_type_ratio_ablation'}:continue
        city=cfg['city'];gdir=root/f'sft_{city}_road_seed42';udir=root/f'h4_type_{city}_u_seed42'
        gcfg=load(gdir/'run.json');ucfg=load(udir/'run.json')
        joint=load(folder/'metrics.json');g=load(gdir/'metrics.json');u=load(udir/'metrics.json')
        keys=['base_model','seed','train_size','val_size','epochs','accumulation_steps','learning_rate','max_context',
            'base_file_manifest_sha256','corpus_sha256','trainable_parameters','total_parameters']
        for k in keys:assert cfg[k]==gcfg[k]==ucfg[k],(folder.name,k)
        assert cfg['max_new_tokens']==gcfg['max_new_tokens'] and cfg['generation_samples']==gcfg['generation_samples']==64
        assert cfg['understanding_samples']==ucfg['understanding_samples']==256
        assert joint['optimizer_steps']==g['optimizer_steps']==u['optimizer_steps']==128
        assert np.array_equal(np.load(folder/'type_predictions.npz')['targets'],np.load(udir/'type_predictions.npz')['targets'])
        hashes={}
        for path,func in [('src/hierarchical_tokenizer/language_train.py','generate'),
                ('src/hierarchical_tokenizer/language_model.py','resize_and_initialize'),
                ('src/hierarchical_tokenizer/language_model.py','attach_lora'),
                ('src/hierarchical_tokenizer/language_model.py','chat_prompt_ids')]:
            a=function_hash(cfg['git_revision'],path,func);b=function_hash(gcfg['git_revision'],path,func)
            assert a==b,(path,func);hashes[func]=a
        for func in ['type_prompt','prepare_type_rows','evaluate_type']:
            a=function_hash(cfg['git_revision'],'src/hierarchical_tokenizer/understanding.py',func)
            assert a==function_hash(ucfg['git_revision'],'src/hierarchical_tokenizer/understanding.py',func),func
            hashes[func]=a
        eg=generation_error(g);ej=generation_error(joint);change=(ej-eg)/max(eg,1e-6)
        fu=u['understanding']['scores']['macro_f1'];fj=joint['understanding']['scores']['macro_f1']
        valid=joint['generation']['successful']==joint['generation']['requested']==64
        gen_pass=bool(valid and change<=.03);type_pass=bool(fj>fu)
        paired=dict(analysis_git_revision=revision(False),joint=folder.name,g_only=gdir.name,u_only=udir.name,
            run_revisions=dict(joint=cfg['git_revision'],g_only=gcfg['git_revision'],u_only=ucfg['git_revision']),
            generation_fraction=cfg['generation_fraction'],task_counts=cfg['task_counts'],
            g_only_error=eg,joint_error=ej,generation_error_relative_increase=change,
            u_only_macro_f1=fu,joint_macro_f1=fj,type_delta_pp=100*(fj-fu),
            all64_valid=valid,generation_gate_passed=gen_pass,type_gate_passed=type_pass,
            gate_passed=gen_pass and type_pass,shared_function_ast_hashes=hashes,
            controls='same corpus bytes/labels, base manifest, total/trainable parameters, train/eval sample counts, 128 updates, seed, optimizer settings; actual task sample composition differs by design',
            scope='Single-seed type-only quick pilot, not all-task H4 or full-parameter scratch baseline')
        name=f'paired_{folder.name}';dump_json(Path('reports/results')/(name+'.json'),paired)
        text=f'# {name}\n\n预注册type干扰gate：{"通过" if paired["gate_passed"] else "未通过"}。\n\nG错误E {eg:.6f}→{ej:.6f}（{change:+.2%}，上限+3%）；类型macro-F1 {fu:.6f}→{fj:.6f}（{100*(fj-fu):+.3f}pp，要求严格改善）。64条有效={valid}。\n\n'
        text+='任何一个子gate失败即本比例失败；不以其它比例的结果覆盖，不据单seed宣称统计显著。完整G八指标及速度/停车/点数/PR-W在各run，不能用E分数替代所有物理质量。\n\n```json\n'+json.dumps(paired,ensure_ascii=False,indent=2)+'\n```\n\n'+Path('docs/h4_type_pilot_method.md').read_text()
        (Path('reports')/(name+'.md')).write_text(text)
        summaries.append(paired)
    print(json.dumps([{k:r[k] for k in ['joint','generation_error_relative_increase','type_delta_pp','gate_passed']} for r in summaries]))


if __name__=='__main__':compare('artifacts/language')
