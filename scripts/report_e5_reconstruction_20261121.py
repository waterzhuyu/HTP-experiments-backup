"""Collect completed native-VAL diagnostics, including gap60 when requested."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ('road_only','rule_gap0s','rule_gap15s','rule_gap30s')
GAP60 = 'rule_gap60s'
VAL_ROWS = {'chengdu': 2605, 'porto': 2422}
BITS_PER_TUPLE = 26


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(*, include_gap60=False):
    layouts = (*LAYOUTS, GAP60) if include_gap60 else LAYOUTS
    results = []
    for city in ('chengdu','porto'):
        population = None
        for layout in layouts:
            folder = ROOT/'artifacts/diagnostics'
            if layout == GAP60:
                folder /= f'stage3_{city}_e5_{layout}_pilot10_native_reconstruction_val_seed42_20261122_attempt1'
            else:
                folder /= f'e5_{city}_{layout}_pilot10_reconstruction_seed42_20261121_attempt3'
            path = folder/'run.json';r = json.loads(path.read_text())
            scope = dict(status='completed', kind='e5_pilot10_native_validation_reconstruction',
                         city=city, layout=layout, seed=42, split='validation', training=False,
                         data_fraction=.1, expected_samples=VAL_ROWS[city], processed_samples=VAL_ROWS[city])
            if any(r.get(key) != value for key, value in scope.items()):
                raise ValueError('Every own arm must have completed: '+str(path))
            rows = [json.loads(x) for x in (folder/'per_trip.jsonl').read_text().splitlines()]
            if digest(folder/'per_trip.jsonl') != r['per_trip_sha256']:
                raise ValueError('Per-trip metric artifact changed')
            ids = [x['traj_id'] for x in rows]
            if ids != sorted(set(ids)) or len(ids) != r['expected_samples'] or len(ids) != r['processed_samples']:
                raise ValueError('Invalid complete canonical evaluation population')
            cohort = [(row['traj_id'], row['points']) for row in rows]
            if population is not None and population != cohort:
                raise ValueError('Paired arms differ in evaluation IDs or per-trip point counts')
            population = cohort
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
            if include_gap60:
                tuples = sum(row['rq_tuples'] for row in rows)
                if not all(level['tuples'] == tuples for level in m['codebook_statistics']):
                    raise ValueError('Per-trip support count disagrees with codebook statistics')
                results[-1].update(native_points=points, rq_tuples=tuples,
                                   nominal_rq_bits_per_point=BITS_PER_TUPLE * tuples / points)
    for result in results:
        baseline=next(x for x in results if x['city']==result['city'] and x['layout']=='road_only')
        result['relative_to_road_only_percent']={
            'target_tokens':100*(result['metrics']['mean_target_tokens']/baseline['metrics']['mean_target_tokens']-1),
            'gps_rmse':100*(result['metrics']['gps']['rmse_m']/baseline['metrics']['gps']['rmse_m']-1)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--five-layout-output', type=Path,
                        help='Write a new paired ten-arm receipt below artifacts/diagnostics')
    args = parser.parse_args()
    if args.five_layout_output is not None:
        path = args.five_layout_output.resolve()
        if not path.is_relative_to(ROOT/'artifacts/diagnostics') or path.suffix != '.json':
            parser.error('Five-layout output must be a JSON file below artifacts/diagnostics')
        rows = collect(include_gap60=True)
        git = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        receipt = dict(kind='stage3_e5_five_layout_native_val_comparison', status='completed',
                       split='validation', seed=42, data_fraction=.1, gpu_hours=0,
                       reporting_git_revision=git, formal_hypothesis_result=False,
                       actual_budget_matched=False, test_dispatch_allowed=False,
                       command=['uv', 'run', '--frozen', 'python',
                                'scripts/report_e5_reconstruction_20261121.py',
                                '--five-layout-output', str(path)],
                       scope='Oracle true route and native support. Nominal bits count RQ values only.',
                       runs=rows)
        with path.open('x') as output:
            json.dump(receipt, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')
        return
    rows=collect()
    porto=[r for r in rows if r['city']=='porto' and r['layout']!='road_only']
    if (len({r['model']['checkpoint_sha256'] for r in porto})!=1
            or any(r['metrics']!=porto[0]['metrics'] for r in porto)):
        raise ValueError('Reported Porto equivalent working points are not identical')
    report=['# E5 固定10%验证集率失真结果（2026-11-21）','',
        '8组已完成冻结CPU评估；seed42单次探索。数据、方法和12项变更表见 docs/e5_pilot10_reconstruction_20261121.md。',
        '真实路线和块点数是oracle重建输入；没有LLM生成或独立TEST结果。未设事后门槛，不据此放行学习式边界。', '',
        '结论：在本次固定10% VAL、seed42、真实路线与块点数条件下，三种规则细切均增加target token数，同时提高GPS及s/l重建误差。Chengdu的token数增加13.07%–21.66%、GPS RMSE增加16.01%–22.12%；Porto分别增加7.33%和9.13%。本轮未满足“规则细切明显好于只按路段”的前置条件，不进入学习式边界。阶段二SFT与其余阶段三/四实验仍未完成。', '',
        'Porto三个gap配置的最终checkpoint SHA与全部汇总指标完全一致，是当前数据下的等价工作点，不能当作三个独立seed复现。', '',
        '![E5 rate–distortion](e5_rate_distortion_20261121.png)', '',
        '| 城市 | 布局 | VAL trips | target tokens/trip | Δtokens | GPS RMSE m | ΔGPS RMSE | s RMSE m | l RMSE m | 真目标oracle RMSE m |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        m=r['metrics'];d=r['relative_to_road_only_percent']
        report.append(f"|{r['city']}|{r['layout']}|{r['samples']}|{m['mean_target_tokens']:.3f}|{d['target_tokens']:+.2f}%|{m['gps']['rmse_m']:.3f}|{d['gps_rmse']:+.2f}%|{m['s_rmse_m']:.3f}|{m['l_rmse_m']:.3f}|{m['true_target_oracle']['rmse_m']:.3g}|")
    report+=['','## 量化健康','', '|城市|布局|逐级 used codes|逐级 perplexity|逐级最大码占比|','|---|---|---|---|---|']
    for r in rows:
        b=r['metrics']['codebook_statistics']
        report.append('|'+r['city']+'|'+r['layout']+'|'+ '/'.join(str(x['used_codes']) for x in b)+'|'+ '/'.join(f"{x['perplexity']:.3f}" for x in b)+'|'+ '/'.join(f"{x['maximum_code_share']:.3%}" for x in b)+'|')
    report+=['','## 可复现记录与解释边界','',
        '所有码率均与既有真实Qwen tokenizer的VAL target长度独立核对；全部对照共用同城canonical trip ID，GPS均值/RMSE、s/l、oracle与码率由逐trip结果按有效点重新汇总核对。',
        's/l分别在同一真值匹配有向道路的局部米制平面投影；道路端点截断、弯道最近投影歧义仍在，不能代替完整GPS误差。',
        'Porto三个gap模型的最终checkpoint文件SHA相同（由各自认证链核验），全部汇总指标也严格相同，应视为相同采样下的等价规则工作点，不能当独立seed或统计复现。',
        '无跨seed均值/方差，无正式显著性或H2/H4门槛结论。尚需空闲GPU完成SFT数值问题定位、对应SFT及生成/理解评估；其他阶段三/四模块也未因此完成。','']
    for r in rows:
        report += [f"### {r['experiment_id']}", '',
            f"评价Git `{r['git_revision']}`；来源模型Git `{r['model']['git_revision']}`，checkpoint SHA `{r['model']['checkpoint_sha256']}`。",
            f"输出 `{r['path']}`；run SHA `{r['run_sha256']}`；CPU总时长 {r['elapsed_seconds']:.2f} 秒，decode+score {r['decode_and_score_seconds']:.2f} 秒，GPU 0小时。",
            '','```sh',"CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "+' '.join(r['command']),'```','']
    report += ['', '## 本轮实际方法与差异表', '',
        (ROOT/'docs/e5_pilot10_reconstruction_20261121.md').read_text().split('\n',1)[1],
        '', '## 本次进度归档与尚未完成项', '',
        f'历史CPU88项流程已核验完成并补回59张遗漏Notion记录，另修正1张旧运行中记录。本轮8个CPU评价均完成，合计{sum(r["elapsed_seconds"] for r in rows):.2f}进程秒、GPU0小时。a11cd0e首次加载因重复认证历史checkpoint主动取消、76b097e首次薄加载因软链接路径比较误报失败，均在解码前退出并保留；实际8组评价Git为22d133cdfb212a61ced91c13c5671c6ad1bac478。', '',
        '2026-11-21 16:49+08资源核查仍为0/8空闲GPU；既有SFT激活诊断55源码SHA全部一致、输出尚不存在、未派发。下一步入口见reports/sft_next_action_20261121.md。尚未完成阶段二正式SFT/生成与理解评价、其余阶段三模块和阶段四统一多任务；TEST持续封存。']
    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    (ROOT/'reports/e5_reconstruction_20261121.json').write_text(json.dumps(dict(scope='descriptive_oracle_native_validation',
        reporting_git_revision=git,porto_gap_working_points_identical=True,runs=rows),ensure_ascii=False,indent=2)+'\n')
    (ROOT/'reports/e5_reconstruction_20261121.md').write_text('\n'.join(report))
    print(json.dumps([dict(city=r['city'],layout=r['layout'],gps_rmse=r['metrics']['gps']['rmse_m'],rate=r['metrics']['mean_target_tokens']) for r in rows]))


if __name__=='__main__':main()
