"""Fixed E-quant pilot gates; logical token rate is not a generation benchmark."""
import json
from pathlib import Path
from .common import dump_json


def read(path):
    return json.loads(Path(path).read_text())


def comparison(base, candidate, base_probe, candidate_probe):
    for arm in ['constant','R','R_T']:
        if base_probe['metrics'][arm]!=candidate_probe['metrics'][arm]:
            raise ValueError(f'Baseline control differs: {arm}')
    a,b=base_probe['metrics']['R_T_P'],candidate_probe['metrics']['R_T_P']
    delta=dict(gps_change=candidate['gps_rmse_m']/base['gps_rmse_m']-1,
               token_reduction=1-candidate['mean_tokens_per_trip']/base['mean_tokens_per_trip'],
               speed_mae_change=b['mean_speed_mps']['mae']/a['mean_speed_mps']['mae']-1,
               stop_mae_change=b['stop_time_fraction']['mae']/a['stop_time_fraction']['mae']-1,
               type_f1_difference=b['trip_type']['macro_f1']-a['trip_type']['macro_f1'])
    gates=dict(codebook_health=all(x['perplexity']>=2 and x['max_share']<.95 for x in candidate['codebooks']),
               gps_within_5pct=delta['gps_change']<=.05,
               logical_tokens_down_20pct=delta['token_reduction']>=.2,
               speed_mae_within_5pct=delta['speed_mae_change']<=.05,
               stop_mae_within_5pct=delta['stop_mae_change']<=.05,
               type_f1_within_3pp=delta['type_f1_difference']>=-.03)
    return dict(differences=delta,gates=gates,candidate_gate_passed=all(gates.values()))


def main():
    out=Path('reports');(out/'results').mkdir(parents=True,exist_ok=True)
    method=Path('docs/quantizer_ablation.md').read_text()
    text=['# E-quant 快速验证', '', '同城固定split/seed42/5ep，复用已完成RQ+aux；只验证tokenizer和冻结probe，不是正式LLM生成。正误差变化表示恶化。', '',
          '|城市|量化器|GPS m|token/trip|token下降|GPS变化|速度MAE变化|停车MAE变化|类型F1差pp|PPL|候选gate|',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    records={};detail=[]
    for city in ['chengdu','porto']:
        baseline_run=read(f'artifacts/pilot/{city}_road_motion_aux_seed42/run.json')
        baseline=read(f'artifacts/pilot/{city}_road_motion_aux_seed42/metrics.json')
        base_probe=read(f'artifacts/probes/probe_{city}_motion_aux_seed42/metrics.json')
        base_probe_run=read(f'artifacts/probes/probe_{city}_motion_aux_seed42/run.json')
        for kind in ['vq','fsq']:
            run_dir=Path(f'artifacts/pilot/{city}_road_{kind}512_aux_seed42')
            probe_dir=Path(f'artifacts/probes/probe_{city}_{kind}512_aux_seed42')
            if not (run_dir/'metrics.json').exists() or not (probe_dir/'metrics.json').exists():continue
            run=read(run_dir/'run.json');metrics=read(run_dir/'metrics.json')
            probe_run=read(probe_dir/'run.json');probe=read(probe_dir/'metrics.json')
            if len({run['cache_sha256'],baseline_run['cache_sha256'],probe_run['cache_sha256'],base_probe_run['cache_sha256']})!=1:
                raise ValueError('Cache hashes differ')
            decision=comparison(baseline,metrics,base_probe,probe)
            key=f'{city}_{kind}512';records[key]=decision
            data=dict(run=run,metrics=metrics,probe_run=probe_run,probe=probe,
                      baseline_run=baseline_run,baseline_metrics=baseline,baseline_probe_run=base_probe_run,baseline_probe=base_probe,decision=decision)
            dump_json(out/'results'/f'quantizer_compare_{key}.json',data)
            d=decision['differences']
            text.append(f"|{city}|{kind}512|{metrics['gps_rmse_m']:.3f}|{metrics['mean_tokens_per_trip']:.2f}|{d['token_reduction']:.2%}|{d['gps_change']:+.2%}|{d['speed_mae_change']:+.2%}|{d['stop_mae_change']:+.2%}|{100*d['type_f1_difference']:+.2f}|{metrics['codebooks'][0]['perplexity']:.3f}|{decision['candidate_gate_passed']}|")
            detail += [f'## {key}', '', f"逐项gate：{json.dumps(decision['gates'],ensure_ascii=False)}", '',
                       f"RQ基线GPS={baseline['gps_rmse_m']:.6f}m；新量化器GPS={metrics['gps_rmse_m']:.6f}m。RQ mean_tokens/trip={baseline['mean_tokens_per_trip']:.6f}。新模型参数={metrics['trainable_parameters']}，量化器参数={metrics['quantizer_trainable_parameters']}。名义pattern容量{metrics['pattern_capacity_bits_per_block']}bit；pattern词表{metrics['pattern_vocab_size']}。", '',
                       '|模型|R_T_P速度MAE m/s|停车MAE|类型macro-F1|R_T增量子门槛|', '|---|---:|---:|---:|---|']
            for label,p in [('RQ',base_probe),(kind,probe)]:
                arm=p['metrics']['R_T_P']
                detail.append(f"|{label}|{arm['mean_speed_mps']['mae']:.6f}|{arm['stop_time_fraction']['mae']:.6f}|{arm['trip_type']['macro_f1']:.6f}|{p['proxy_gate_passed']}|")
            detail += ['', '完整run/config/checkpoint/cache SHA与其它probe arms在同名JSON、逐训练和逐probe报告。', '']
    text+=['',*detail,'## 范围', '',
           '候选gate只决定是否值得进入后续生成评测；不能把逻辑序列缩短当作实测LLM加速。RQ的26-bit与单码本9-bit容量不同；VQ与FSQ虽同512容量，投影维数/loss/初始化连带变化已明确。所有指标来自反复探索的同validation，不是独立确认。', '',method]
    (out/'quantizer_conclusion.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(records,ensure_ascii=False))


if __name__=='__main__':
    main()
