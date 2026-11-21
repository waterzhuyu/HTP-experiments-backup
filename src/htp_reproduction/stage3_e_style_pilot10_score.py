"""Score generated same-route diversity and quality from frozen blind E-style arms."""

import argparse
from datetime import datetime, timezone
from itertools import combinations
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY, PilotNativeDataset
from .stage2_generation_decode import EmittedDecoder
from .stage2_generation_decode_run import decode_row
from .stage2_generation_metrics import interval_metres, score_generated_population
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_pilot10_prediction_source import validate_raw_row
from .stage2_pilot10_task_corpus import pin, verify_code
from . import stage3_e_style_pilot10_infer as run_infer
from . import stage3_e_style_pilot10_pairs as pairs
from .stage3_e5_pilot10_training import code_paths

KIND = 'stage3_e_style_pilot10_score'
CALIBRATION = 'stage3_e_style_pilot10_train_calibration'
FEATURES = ('log_positive_seconds', 'mean_log_speed', 'stop_time_fraction', 'mean_log_abs_acceleration')
DIVERSITY_LIFT = .10
COVERAGE_DROP = .02
QUALITY_GROWTH = .05
BOOTSTRAPS = 2000
QUALITY_METRICS = {
    'pr_wasserstein_m': ('spatial', 'additional', 'pr_wasserstein_m'),
    'speed_js': ('physical', 'speed_js_all_trips_extended'),
    'stop_js': ('physical', 'longest_stop_js_all_trips_extended'),
    'point_count_js': ('physical', 'point_count_js_all_trips_extended'),
}


def feature(gps, seconds):
    delta = np.diff(seconds)
    valid = delta > 0
    if not valid.any():
        return np.full(len(FEATURES), np.nan)
    weight = delta[valid]
    speed = np.zeros_like(delta, dtype=float)
    speed[valid] = np.clip(interval_metres(np.asarray(gps, dtype=float))[valid] / weight, 0., 60.)
    moving = np.average(np.log1p(speed[valid]), weights=weight)
    stopped = np.average(speed[valid] <= .5, weights=weight)
    adjacent = valid[:-1] & valid[1:]
    accel = 0.
    if adjacent.any():
        midpoint = ((delta[:-1]+delta[1:])*.5)[adjacent]
        absolute = np.clip(np.abs(np.diff(speed)[adjacent]) / midpoint, 0., 12.)
        accel = np.average(np.log1p(absolute), weights=midpoint)
    return np.array([np.log1p(weight.sum()), moving, stopped, accel])


def calibrate(a, report):
    dataset = PilotNativeDataset(a.city, a.manifest, 'train')
    data = np.asarray([feature(row['gps_seq'], np.asarray(row['time_seq'], dtype=float))
                       for row in dataset.records])
    used = np.isfinite(data).all(axis=1)
    if not used.any():
        raise ValueError('No TRAIN trips support physical diversity scaling')
    center = data[used].mean(axis=0)
    raw_scale = data[used].std(axis=0)
    scale = np.where(raw_scale > 0, raw_scale, 1.)
    evidence = dataset.source['evidence']
    evidence.recheck()
    report.update(train_rows=len(used), supported_train_rows=int(used.sum()), center=center.tolist(),
                  scale=scale.tolist(), features=list(FEATURES), population_manifest=str(a.manifest),
                  manifest_sha256=evidence.hashes[str(a.manifest/'run.json')], source_sha256=evidence.hashes.copy())


def raw_rows(root, digest, a, c, tok, requests, layout, arm, e):
    r = pairs.checked_record(root/'run.json', digest, e)
    pairs.require(r, dict(kind=run_infer.KIND, mode='infer', status='completed', city=c['city'], variant=c['variant'],
                          arm=arm, requested=len(requests), completed_samples=len(requests), split='validation',
                          public_layout_sha256=layout, seed=pairs.SEED, corpus_sha256=a.corpus_sha256,
                          verification_sha256=a.verification_sha256, test_dispatch_allowed=False,
                          proof_no_val_labels=True, max_new_tokens=run_infer.HORIZON, sampling=run_infer.SAMPLING))
    verify_code(r, e, sources=code_paths(run_infer.__file__))
    pin(e, r['source_sha256'])
    matched = []
    seen = set()
    for shard in r['shards']:
        path = owned(Path(shard['path']))
        if path.parent != root/'predictions' or path in seen:
            raise ValueError('Prediction paths must be unique and local to the bound run')
        seen.add(path)
        e.check(path, shard['sha256'])
        block = pq.read_table(path)
        if block.num_rows != shard['rows'] or block.schema != run_infer.SCHEMA:
            raise ValueError('Prediction shard count, layout or schema changed')
        matched.extend(block.to_pylist())
    if seen != set((root/'predictions').glob('*.parquet')):
        raise ValueError('Prediction inventory differs')
    for row, request in zip(matched, requests, strict=True):
        fields = ('traj_id', 'given_route', 'prefix_tokens', 'replicate', 'assigned_code', 'generation_seed')
        pairs.require(row, {k: request[k] for k in fields})
        if row['match_status'] != 'full_native':
            raise ValueError('Style inference must preserve all full-native given-route requests')
        validate_raw_row(row, tok, r)
    return matched, r


def decoder_assets(c, evidence):
    folder = owned(Path(c['source_corpus']))
    run = pairs.checked_record(folder/'run.json', c['source_sha256'][str(folder/'run.json')], evidence)
    model, codec, proof = load_terminal_pilot10(Path(run['tokenizer_run']), city=c['city'],
                                               variant=c['variant'], manifest_path=Path(c['population_manifest']))
    if proof != c['model_provenance'] or proof != run['model_provenance']:
        raise ValueError('Frozen decoder is outside the paired Qwen targets')
    data = codec['data']
    path = data/'rn/edge_info.csv'
    evidence.check(path, codec['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(path)
    decoder = EmittedDecoder(model, roads, codec['cfg']['mbr'], codec['prepared']['normalization'],
                             variant=c['variant'], city=c['city'])
    return decoder, roads, codec


def decode_arm(rows, ids, decoder):
    n = len(ids)
    signals = np.full((n, pairs.REPLICATES, len(FEATURES)), np.nan)
    decoded = [[] for _ in range(pairs.REPLICATES)]
    for i, row in enumerate(rows):
        trip, replica = divmod(i, pairs.REPLICATES)
        if row['traj_id'] != ids[trip] or row['replicate'] != replica:
            raise ValueError('Blind decode population order changed')
        outcome = decode_row(row, decoder)
        if outcome['status'] == 'decoded':
            signals[trip, replica] = feature(outcome['gps_traj'], np.asarray(outcome['timestamps_s']))
        decoded[replica].append(outcome)
    return signals, decoded


def cluster_lower(delta, user_index):
    if len(delta) != len(user_index) or not len(delta):
        raise ValueError('Expected whole VAL user population')
    sums = np.bincount(user_index, weights=delta)
    sizes = np.bincount(user_index)
    rng = np.random.default_rng(pairs.SEED)
    estimates = np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        sampled = rng.integers(len(sums), size=len(sums))
        estimates[i] = sums[sampled].sum() / sizes[sampled].sum()
    return float(np.quantile(estimates, .05))


def diversity(left, right, user_index, scale):
    if left.shape != right.shape or left.shape != (len(user_index), pairs.REPLICATES, len(FEATURES)):
        raise ValueError('Same-route matched intervention tensors required')
    i, j = np.asarray(list(combinations(range(pairs.REPLICATES), 2))).T
    def distances(values):
        d = np.linalg.norm((values[:, i] - values[:, j]) / scale, axis=-1) / np.sqrt(len(FEATURES))
        valid = np.isfinite(d)
        return np.where(valid, d, 0.), valid
    control, valid_control = distances(left)
    styled, valid_styled = distances(right)
    common = valid_control & valid_styled
    control_mean, style_mean = float(control.mean()), float(styled.mean())
    delta = style_mean - control_mean
    lift = delta/control_mean if control_mean > 0 else None
    lower = cluster_lower((styled-control).mean(axis=1), user_index)
    summary = dict(pairs_requested=int(common.size), common_complete_pairs=int(common.sum()),
        control_pair_coverage=float(valid_control.mean()), style_pair_coverage=float(valid_styled.mean()),
        neutral_diversity=control_mean, style_diversity=style_mean, difference=delta,
        relative_lift=lift, difference_lcb95=lower, val_users=len(np.unique(user_index)),
        common_pair_diversity_difference=float((styled-control)[common].mean()) if common.any() else None,
        passed=(lift is not None and lift >= DIVERSITY_LIFT and lower > 0
                and float(valid_styled.mean()) >= float(valid_control.mean()) - COVERAGE_DROP))
    return summary


def metric_tree(row, path):
    for key in path:
        row = row[key]
    return row


def quality_control(left, right):
    rows = {}
    for name, path in QUALITY_METRICS.items():
        values = [[metric_tree(m, path) for m in arm] for arm in (left, right)]
        means = [float(np.mean(x)) if all(y is not None for y in x) else None for x in values]
        passed = (None not in means and means[1] <= (1+QUALITY_GROWTH)*means[0])
        rows[name] = dict(neutral=means[0], style=means[1], passed=passed)
    cover = [float(np.mean([m['valid_generation_coverage'] for m in results])) for results in (left,right)]
    passed = cover[1] >= cover[0] - COVERAGE_DROP
    return dict(decoded_coverage=dict(neutral=cover[0], style=cover[1], passed=passed), metrics=rows,
                passed=passed and all(x['passed'] for x in rows.values()))


def assess(a, report):
    evidence = Evidence()
    c, receipt, tok, neutral, styles, ids = run_infer.corpus_context(a, evidence)
    outputs = {}
    for arm in pairs.ARMS:
        requests, layout = run_infer.public_requests(a, c, receipt, neutral, styles, ids, evidence, arm=arm)
        path = getattr(a, arm+'_inference')
        digest = getattr(a, arm+'_inference_sha256')
        outputs[arm] = raw_rows(path, digest, a, c, tok, requests, layout, arm, evidence)
    if outputs['neutral'][1]['training_pairing'] != outputs['style'][1]['training_pairing']:
        raise ValueError('Scored arms do not have identical actual matched training budgets and order')
    calibration = pairs.checked_record(a.calibration/'run.json', a.calibration_sha256, evidence)
    manifest = owned(Path(c['population_manifest']))
    evidence.check(manifest/'run.json', calibration['manifest_sha256'])
    pairs.require(calibration, dict(kind=CALIBRATION, status='completed', city=c['city'],
                                   population_manifest=str(manifest), test_dispatch_allowed=False,
                                   features=list(FEATURES), policy=POLICY))
    verify_code(calibration, evidence, sources=source_paths())
    scale = np.asarray(calibration['scale'], dtype=float)
    if scale.shape != (len(FEATURES),) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Physical diversity requires authenticated positive TRAIN scales')
    decoder, roads, codec = decoder_assets(c, evidence)
    # Scoring-only native references cannot enter prompts, sampler or decoder.
    references = reference_rows(codec, 'validation')
    if [row['traj_id'] for row in references] != ids.tolist():
        raise ValueError('Scoring references differ from the certified blind request population')
    raw_path = codec['data']/'traj.parquet'
    evidence.check(raw_path, codec['prepared']['source_sha256']['traj.parquet'])
    raw = pd.read_parquet(raw_path, columns=['traj_id', 'user_id']).iloc[codec['indices']['validation']]
    if raw.traj_id.tolist() != ids.tolist() or raw.user_id.isna().any():
        raise ValueError('Validation user clusters differ from the canonical scored cohort')
    groups = np.unique(raw.user_id.to_numpy(), return_inverse=True)[1]
    val_quality, signals = {}, {}
    for arm in pairs.ARMS:
        signals[arm], by_replica = decode_arm(outputs[arm][0], ids, decoder)
        val_quality[arm] = [score_generated_population(references, rows, roads, c['city'])
                            for rows in by_replica]
    result = diversity(signals['neutral'], signals['style'], groups, scale)
    quality = quality_control(val_quality['neutral'], val_quality['style'])
    report.update(city=c['city'], variant=c['variant'], validation_layout_sha256=layout,
                  diversity=result, quality=quality, per_replica_metrics=val_quality,
                  generation_gate_passed=result['passed'] and quality['passed'],
                  endpoint_leakage_gate_passed=c['endpoint_leakage_gate_passed'],
                  experiment_gate_passed=result['passed'] and quality['passed'] and c['endpoint_leakage_gate_passed'])
    path = a.output/'generated_style_features.npz'
    with path.open('xb') as f:
        np.savez(f, traj_ids=ids, neutral=signals['neutral'], style=signals['style'], scale=scale,
                 feature_names=np.asarray(FEATURES))
    pin(evidence, codec['evidence'].hashes)
    evidence.recheck()
    report.update(source_sha256=evidence.hashes.copy(), feature_file_sha256=sha256(path))


def source_paths():
    return sorted(set(code_paths(__file__)) | {
        'third_party/htp/stage4_evaluation.py', 'third_party/htp/stage3_traj_generation.py'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('calibrate', 'score'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--city', choices=pairs.CADENCE)
    p.add_argument('--manifest', type=Path)
    paths = ('corpus', 'verification', 'calibration', 'neutral-inference', 'style-inference')
    for name in paths:
        p.add_argument('--'+name, type=Path)
        p.add_argument('--'+name+'-sha256')
    a = p.parse_args()
    fields = tuple(name.replace('-', '_') for name in paths)
    if a.mode == 'calibrate':
        if a.city is None or a.manifest is None or any(getattr(a, key) is not None for key in fields):
            p.error('TRAIN calibration needs city and manifest only')
    elif a.city is not None or a.manifest is not None or any(
            getattr(a, key) is None or not getattr(a, key+'_sha256') for key in fields):
        p.error('Scoring requires exact paired corpus, independent proof, calibration, and both arms')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Style calibration and scoring require CPU only')
    for name in (*fields, 'manifest', 'output'):
        if getattr(a, name) is not None:
            setattr(a, name, owned(getattr(a, name)))
    torch.set_num_threads(1)
    commit = revision()
    hashes = {name:sha256(ROOT/name) for name in source_paths()}
    a.output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    r = dict(kind=CALIBRATION if a.mode == 'calibrate' else KIND, status='running', mode=a.mode,
             city=a.city, seed=pairs.SEED, policy=POLICY, data_fraction=.1, test_dispatch_allowed=False,
             device='cpu', gpu_hours=0, git_revision=commit, source_code_sha256=hashes,
             thresholds=dict(relative_diversity_lift=DIVERSITY_LIFT, coverage_loss=COVERAGE_DROP,
                             relative_quality_degradation=QUALITY_GROWTH, bootstrap=BOOTSTRAPS),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(a.output/'run.json', r)
    try:
        if a.mode == 'calibrate':
            calibrate(a, r)
        else:
            assess(a, r)
        if any(sha256(ROOT/name) != h for name, h in hashes.items()):
            raise ValueError('E-style scoring source changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-began)
        dump_json(a.output/'run.json', r)


if __name__ == '__main__':
    main()
