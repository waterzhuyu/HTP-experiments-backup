import json
from pathlib import Path
from .common import dump_json


def main():
    method=Path('docs/frozen_probe_method.md').read_text()
    out=Path('reports');(out/'results').mkdir(parents=True,exist_ok=True)
    summary=['# 冻结表示探测结果','','全部为same exploratory validation、seed42，不是独立确认或HTP复现。正的MAE下降表示改善。','','|run|速度MAE下降 R+T+P vs R+T|停车MAE下降|类型macro-F1差|双proxy门槛|','|---|---:|---:|---:|---|']
    for path in sorted(Path('artifacts/probes').glob('*')):
        if not (path/'metrics.json').exists():continue
        r=json.loads((path/'run.json').read_text());m=json.loads((path/'metrics.json').read_text())
        run_method=Path('docs/weighted_probe_method.md').read_text() if r.get('pooling')=='backward_seconds' else method
        dump_json(out/'results'/(r['experiment_id']+'.json'),dict(run=r,results=m))
        command=f"CUDA_VISIBLE_DEVICES={r['cuda_visible_devices']} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 uv run python -m hierarchical_tokenizer.probe --run {Path(r['checkpoint']).parent} --output {path} --pooling {r.get('pooling','mean')}"
        rows=['|输入组|类型macro-F1|速度MAE m/s|停车比例MAE|','|---|---:|---:|---:|']
        for arm,metrics in m['metrics'].items():rows.append(f"|{arm}|{metrics['trip_type']['macro_f1']:.4f}|{metrics['mean_speed_mps']['mae']:.4f}|{metrics['stop_time_fraction']['mae']:.4f}|")
        if 'prior_proxy_increment' in m:
            rows+=['','|输入组|相对速度MAE|低速时间比例MAE|','|---|---:|---:|']
            for arm,metrics in m['metrics'].items():
                rows.append(f"|{arm}|{metrics['relative_mean_speed']['mae']:.6f}|{metrics['congestion_fraction']['mae']:.6f}|")
            rows+=['',f"本模型R_TS_P对R_TS的增量子门槛：{m['prior_proxy_gate_passed']}；不得代替relative对absolute的配对H3门槛。"]
        delta=m['increment_over_road_time'];summary.append(f"|{r['experiment_id']}|{delta['mean_speed_mps']:.2%}|{delta['stop_time_fraction']:.2%}|{delta['trip_type_macro_f1']:+.4f}|{m['proxy_gate_passed']}|")
        text=f"# {r['experiment_id']}\n\n状态：completed。预定义双运动proxy门槛：{m['proxy_gate_passed']}。负结果保留；不能把proxy增量等同语义或LLM任务提升。\n\nGit: {r['git_revision']}\n\n```bash\ncd /workspace/guozuyu/HTP-hierarchical-tokenizer\n{command}\n```\n\n"+'\n'.join(rows)+'\n\n'+run_method+'\n\n完整解析记录与结果：\n\n```json\n'+json.dumps(dict(run=r,results=m),indent=2,ensure_ascii=False)+'\n```\n'
        if r['training_config'].get('motion_aux_weight',0)>0:
            text+='\n\n'+Path('docs/motion_auxiliary_ablation.md').read_text()
        if r['training_config'].get('prior_path'):
            text+='\n\n'+Path('docs/residual_prior_ablation.md').read_text()
            text+='\n\n'+Path('docs/prior_probe_evaluation.md').read_text()
        if 'priors_full/' in r['training_config'].get('prior_path',''):
            text+='\n\n'+Path('docs/full_prior_model_ablation.md').read_text()
        if r['training_config'].get('quantizer_type','rq')!='rq':
            text+='\n\n本记录的单码本方法以以下E-quant节覆盖历史RQ4基线描述；所有源tokenizer模块冻结，未执行GPS解码。\n\n'+Path('docs/quantizer_ablation.md').read_text()
            text+='\n\n'+Path('docs/quantizer_probe_evaluation.md').read_text()
        (out/(r['experiment_id']+'.md')).write_text(text)
    (out/'probe_summary.md').write_text('\n'.join(summary)+'\n')
    print('\n'.join(summary))


if __name__=='__main__':main()
