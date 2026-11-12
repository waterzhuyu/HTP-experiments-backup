"""Report both E3' prior populations without mixing their target definitions."""
import json
import math
from pathlib import Path

from .common import dump_json


def read(path):
    return json.loads(Path(path).read_text())


def health(metrics):
    return all(c['perplexity'] >= 2 and c['max_share'] < .95 for c in metrics['codebooks'])


def compare(absolute, relative, abs_probe, rel_probe):
    # Baseline targets/controls must be identical within a paired comparison.
    for arm in ['constant', 'R', 'R_T', 'R_TS']:
        if abs_probe['metrics'][arm] != rel_probe['metrics'][arm]:
            raise ValueError(f'Paired control differs: {arm}')
    ppl = lambda m: math.exp(sum(math.log(c['perplexity']) for c in m['codebooks']) / 4)
    share = lambda m: sum(c['max_share'] for c in m['codebooks']) / 4
    reductions = {t: 1 - rel_probe['metrics']['R_TS_P'][t]['mae'] / abs_probe['metrics']['R_TS_P'][t]['mae']
                  for t in ['relative_mean_speed', 'congestion_fraction', 'mean_speed_mps', 'stop_time_fraction']}
    delta = dict(gps_relative_change=relative['gps_rmse_m'] / absolute['gps_rmse_m'] - 1,
                 ppl_geomean_relative_change=ppl(relative) / ppl(absolute) - 1,
                 mean_maxshare_difference=share(relative) - share(absolute),
                 R_TS_P_mae_reductions=reductions,
                 R_TS_P_type_macro_f1_difference=rel_probe['metrics']['R_TS_P']['trip_type']['macro_f1'] - abs_probe['metrics']['R_TS_P']['trip_type']['macro_f1'])
    gates = dict(relative_codebooks_healthy=health(relative), gps_within_5pct=delta['gps_relative_change'] <= .05,
                 ppl_geomean_up_5pct=delta['ppl_geomean_relative_change'] >= .05,
                 mean_maxshare_nonincreasing=delta['mean_maxshare_difference'] <= 0,
                 relative_speed_mae_down_5pct=reductions['relative_mean_speed'] >= .05,
                 congestion_mae_down_5pct=reductions['congestion_fraction'] >= .05)
    return dict(absolute_healthy=health(absolute), relative_healthy=health(relative),
                absolute_ppl_geomean=ppl(absolute), relative_ppl_geomean=ppl(relative),
                absolute_mean_maxshare=share(absolute), relative_mean_maxshare=share(relative),
                differences=delta, gates=gates, paired_h3_pilot_passed=all(gates.values()))


def main():
    out = Path('reports'); (out / 'results').mkdir(parents=True, exist_ok=True)
    base_method = Path('docs/residual_prior_ablation.md').read_text()
    full_method = Path('docs/full_prior_model_ablation.md').read_text()
    rows = ['# E3′ 残差韵律配对结果', '',
            '全部为固定1024 TRAIN/256探索validation、seed42、5ep；不是HTP复现、多seed确认或LLM生成。统计population与神经训练数据量分别记录。不同prior版本产生不同proxy标签，禁止跨版本直接比较proxy MAE。', '',
            '|统计表|城市|GPS绝对→相对 m|GPS变化|PPL几何均值变化|平均maxshare变化|相对速度MAE下降|低速比例MAE下降|H3配对|',
            '|---|---|---:|---:|---:|---:|---:|---:|---|']
    pairs = {}
    detail = []
    for suffix, prior_dir in [('prior', 'priors'), ('fullprior', 'priors_full')]:
        for city in ['chengdu', 'porto']:
            manifest_path = Path(f'artifacts/{prior_dir}/{city}/manifest.json')
            if manifest_path.exists():
                manifest = read(manifest_path)
                compact = {k: v for k, v in manifest.items() if k not in ['training_rows', 'training_row_indices', 'training_traj_ids']}
                if 'training_rows' in manifest:
                    compact['training_rows_count'] = len(manifest['training_rows'])
                    compact['exact_ids_location'] = str(manifest_path)
                key = f'prior_{suffix}_{city}'
                dump_json(out / 'results' / f'{key}.json', compact)
                text = '# ' + key + '\n\n确定性统计数据审计；无神经训练。\n\n' + base_method
                if suffix == 'fullprior': text += '\n\n' + Path('docs/full_prior_scope.md').read_text()
                text += '\n\n```json\n' + json.dumps(compact, indent=2, ensure_ascii=False) + '\n```\n'
                (out / f'{key}.md').write_text(text)
            runs = {}; probes = {}
            for v in ['absolute', 'relative']:
                run_dir = Path(f'artifacts/pilot/{city}_road_{v}_{suffix}_seed42')
                probe_dir = Path(f'artifacts/probes/probe_{city}_{v}_{suffix}_seed42')
                if (run_dir / 'metrics.json').exists() and (probe_dir / 'metrics.json').exists():
                    runs[v] = dict(run=read(run_dir/'run.json'), metrics=read(run_dir/'metrics.json'))
                    probes[v] = dict(run=read(probe_dir/'run.json'), metrics=read(probe_dir/'metrics.json'))
                    if runs[v]['run']['prior_sha256'] != probes[v]['run']['prior_sha256']:
                        raise ValueError('Training/probe prior mismatch')
            if len(runs) != 2: continue
            if runs['absolute']['run']['prior_sha256'] != runs['relative']['run']['prior_sha256']:
                raise ValueError('Paired priors differ')
            a, b = runs['absolute']['metrics'], runs['relative']['metrics']
            pair = compare(a, b, probes['absolute']['metrics'], probes['relative']['metrics'])
            pair.update(city=city, prior_scope=suffix, runs=runs, probes=probes)
            key = f'{city}_{suffix}'; pairs[key] = pair
            dump_json(out / 'results' / f'paired_h3_{key}.json', pair)
            d = pair['differences']; red = d['R_TS_P_mae_reductions']
            rows.append(f"|{suffix}|{city}|{a['gps_rmse_m']:.3f}→{b['gps_rmse_m']:.3f}|{d['gps_relative_change']:+.2%}|{d['ppl_geomean_relative_change']:+.2%}|{d['mean_maxshare_difference']:+.4f}|{red['relative_mean_speed']:+.2%}|{red['congestion_fraction']:+.2%}|{pair['paired_h3_pilot_passed']}|")
            detail += [f'## {key}', '', f"绝对控制健康={pair['absolute_healthy']}；相对模型健康={pair['relative_healthy']}。门槛逐项：{json.dumps(pair['gates'], ensure_ascii=False)}。", '',
                       f"R_TS_P旧任务变化：绝对速度MAE下降{red['mean_speed_mps']:+.2%}、停车MAE下降{red['stop_time_fraction']:+.2%}、类型macro-F1差{100*d['R_TS_P_type_macro_f1_difference']:+.2f}pp。", '',
                       '|模型|相对速度MAE|低速比例MAE|R_TS增量子门槛|逐层PPL|逐层maxshare|', '|---|---:|---:|---|---|---|']
            for v in ['absolute', 'relative']:
                p = probes[v]['metrics']; m = runs[v]['metrics']; arm = p['metrics']['R_TS_P']
                ppls = ' / '.join(format(x['perplexity'], '.3f') for x in m['codebooks'])
                shares = ' / '.join(format(x['max_share'], '.4f') for x in m['codebooks'])
                detail.append(f"|{v}|{arm['relative_mean_speed']['mae']:.6f}|{arm['congestion_fraction']['mae']:.6f}|{p['prior_proxy_gate_passed']}|{ppls}|{shares}|")
            detail += ['', '单模型增量通过不代表配对H3通过；不依据诊断/分类结果重新选择epoch。', '']
    rows += ['', *detail, '## 决策边界', '',
             '未通过的相对残差配置不进入后续LLM SFT主候选。继续以已通过proxy筛选的绝对local_motion+aux模型为模块消融参考；本轮不追加seed或调阈值。E-quant及其它模块、H2生成、H4联合SFT仍待执行。', '',
             '典型值条件使用真实时刻/后向Δt；decoder主指标还使用原点数，不能当作token-only生成。完整map matching前缀依赖与CRS外部核对仍未解决；道路可重叠；同一validation反复探索，不声称独立确认。', '',
             base_method, '', full_method]
    (out / 'residual_prior_conclusion.md').write_text('\n'.join(rows) + '\n')
    print(json.dumps({k: dict(paired_h3_pilot_passed=v['paired_h3_pilot_passed'], differences=v['differences'], gates=v['gates']) for k, v in pairs.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
