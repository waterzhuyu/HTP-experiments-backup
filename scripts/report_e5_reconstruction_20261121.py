"""Collect only completed eight-arm native-VAL diagnostics; never set a gate."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ('road_only','rule_gap0s','rule_gap15s','rule_gap30s')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    results = []
    for city in ('chengdu','porto'):
        population = None
        for layout in LAYOUTS:
            folder = ROOT/f'artifacts/diagnostics/e5_{city}_{layout}_pilot10_reconstruction_seed42_20261121_attempt2'
            path = folder/'run.json';r = json.loads(path.read_text())
            if r['status'] != 'completed' or r['city'] != city or r['layout'] != layout:
                raise ValueError('Every own arm must have completed: '+str(path))
            rows = [json.loads(x) for x in (folder/'per_trip.jsonl').read_text().splitlines()]
            if digest(folder/'per_trip.jsonl') != r['per_trip_sha256']:
                raise ValueError('Per-trip metric artifact changed')
            ids = [x['traj_id'] for x in rows]
            if ids != sorted(set(ids)) or len(ids) != r['expected_samples'] or len(ids) != r['processed_samples']:
                raise ValueError('Invalid complete canonical evaluation population')
            if population is not None and population != ids:
                raise ValueError('Paired arms differ in evaluation IDs')
            population = ids
            points = sum(x['points'] for x in rows)
            m = r['metrics']
            calculated = dict(gps_rmse_m=math.sqrt(sum(x['gps_mse_m2']*x['points'] for x in rows)/points),
                gps_mean_m=sum(x['gps_mean_m']*x['points'] for x in rows)/points,
                s_rmse_m=math.sqrt(sum(x['s_mse_m2']*x['points'] for x in rows)/points),
                l_rmse_m=math.sqrt(sum(x['l_mse_m2']*x['points'] for x in rows)/points),
                oracle_rmse_m=math.sqrt(sum(x['oracle_mse_m2']*x['points'] for x in rows)/points),
                mean_target_tokens=sum(x['target_tokens'] for x in rows)/len(rows))
            expected=dict(gps_rmse_m=m['gps']['rmse_m'],gps_mean_m=m['gps']['mean_m'],
                s_rmse_m=m['s_rmse_m'],l_rmse_m=m['l_rmse_m'],
                oracle_rmse_m=m['true_target_oracle']['rmse_m'],mean_target_tokens=m['mean_target_tokens'])
            if points != m['gps']['points'] or any(not math.isclose(v,expected[k],rel_tol=1e-10,abs_tol=1e-10)
                                                   for k,v in calculated.items()):
                raise ValueError('Point-weighted per-trip metrics disagree with run')
            corpus=ROOT/f'artifacts/stage3_e5_tasks/stage3_{city}_e5_{layout}_pilot10_given_route_corpus_seed42_attempt1/run.json'
            c=json.loads(corpus.read_text())
            if c['status']!='completed' or not math.isclose(c['splits']['validation']['token_lengths']['target']['mean'],
                m['mean_target_tokens'],rel_tol=0,abs_tol=1e-12):
                raise ValueError('Grammar rate differs from original Qwen tokenizer target cost')
            results.append(dict(city=city,layout=layout,experiment_id=r['experiment_id'],
                path=str(folder),git_revision=r['git_revision'],run_sha256=digest(path),
                model=r['model_provenance'],samples=len(rows),metrics=m,
                elapsed_seconds=r['elapsed_seconds'],decode_and_score_seconds=r['decode_and_score_seconds'],
                command=r['command'],corpus_run_sha256=digest(corpus),per_trip_sha256=r['per_trip_sha256']))
    for result in results:
        baseline=next(x for x in results if x['city']==result['city'] and x['layout']=='road_only')
        result['relative_to_road_only_percent']={
            'target_tokens':100*(result['metrics']['mean_target_tokens']/baseline['metrics']['mean_target_tokens']-1),
            'gps_rmse':100*(result['metrics']['gps']['rmse_m']/baseline['metrics']['gps']['rmse_m']-1)}
    return results


def main():
    rows=collect()
    report=['# E5 固定10%验证集率失真结果（2026-11-21）','',
        '8组已完成冻结CPU评估；seed42单次探索。数据、方法和12项变更表见 docs/e5_pilot10_reconstruction_20261121.md。',
        '真实路线和块点数是oracle重建输入；没有LLM生成或独立TEST结果。未设事后门槛，不据此放行学习式边界。', '',
        '| 城市 | 布局 | VAL trips | target tokens/trip | Δtokens | GPS RMSE m | ΔGPS RMSE | s RMSE m | l RMSE m | 真目标oracle RMSE m |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['metrics'];d=r['relative_to_road_only_percent']
        report.append(f"|{r['city']}|{r['layout']}|{r['samples']}|{m['mean_target_tokens']:.3f}|{d['target_tokens']:+.2f}%|{m['gps']['rmse_m']:.3f}|{d['gps_rmse']:+.2f}%|{m['s_rmse_m']:.3f}|{m['l_rmse_m']:.3f}|{m['true_target_oracle']['rmse_m']:.3f}|")
    report+=['','## 量化健康','', '|城市|布局|逐级 used codes|逐级 perplexity|逐级最大码占比|','|---|---|---|---|---|']
    for r in rows:
        b=r['metrics']['codebook_statistics']
        report.append('|'+r['city']+'|'+r['layout']+'|'+ '/'.join(str(x['used_codes']) for x in b)+'|'+ '/'.join(f"{x['perplexity']:.3f}" for x in b)+'|'+ '/'.join(f"{x['maximum_code_share']:.3%}" for x in b)+'|')
    report+=['','## 可复现记录与解释边界','',
        '所有码率均与既有真实Qwen tokenizer的VAL target长度独立核对；全部对照共用同城canonical trip ID，GPS均值/RMSE、s/l、oracle与码率由逐trip结果按有效点重新汇总核对。',
        's/l分别在同一真值匹配有向道路的局部米制平面投影；道路端点截断、弯道最近投影歧义仍在，不能代替完整GPS误差。',
        'Porto三个gap模型的最终checkpoint文件SHA相同（由各自认证链核验）；如指标相同，应视为相同采样下的等价规则工作点，不能当独立seed或统计复现。',
        '无跨seed均值/方差，无正式显著性或H2/H4门槛结论。尚需空闲GPU完成SFT数值问题定位、对应SFT及生成/理解评估；其他阶段三/四模块也未因此完成。','']
    for r in rows:
        report += [f"### {r['experiment_id']}", '',
            f"评价Git `{r['git_revision']}`；来源模型Git `{r['model']['git_revision']}`，checkpoint SHA `{r['model']['checkpoint_sha256']}`。",
            f"输出 `{r['path']}`；run SHA `{r['run_sha256']}`；CPU总时长 {r['elapsed_seconds']:.2f} 秒，decode+score {r['decode_and_score_seconds']:.2f} 秒，GPU 0小时。",
            '','```sh',"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "+' '.join(r['command']),'```','']
    (ROOT/'reports/e5_reconstruction_20261121.json').write_text(json.dumps(dict(scope='descriptive_oracle_native_validation',runs=rows),ensure_ascii=False,indent=2)+'\n')
    (ROOT/'reports/e5_reconstruction_20261121.md').write_text('\n'.join(report))
    print(json.dumps([dict(city=r['city'],layout=r['layout'],gps_rmse=r['metrics']['gps']['rmse_m'],rate=r['metrics']['mean_target_tokens']) for r in rows]))


if __name__=='__main__':main()
