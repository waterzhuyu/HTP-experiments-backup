"""Fit and compare four E-detail heads on complete authenticated pilot caches."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_cost import cpu_slot
from .stage3_e5_pilot10_training import code_paths
from .stage3_e_detail_pilot10_cache import TRAIN_FIELDS, authenticated_cache, collect_trips
from .stage3_e_detail_pilot10_heads import FlowHead, LocalHead, OFFSET_SCALE_M, flow_batch
from .stage3_e_detail_pilot10_metrics import BATCH_TRIPS, batches, evaluate

HEADS = ('regression', 'gaussian', 'ar1', 'flow')
EPOCHS = 5


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def fit(model, kind, train, output):
    arrays, offsets = train
    count = len(offsets) - 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    shuffle = torch.Generator().manual_seed(42)
    flow_rng = torch.Generator().manual_seed(42043)
    steps = 0
    started = time.monotonic()
    with (output / 'history.jsonl').open('x') as journal:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            losses, points = [], 0
            for ids in batches(torch.randperm(count, generator=shuffle).numpy()):
                x, y, gap, reset = collect_trips(arrays, offsets, ids, TRAIN_FIELDS)
                y = y / OFFSET_SCALE_M
                optimizer.zero_grad(set_to_none=True)
                if kind == 'flow':
                    loss = model.loss(*flow_batch(x, y, reset), flow_rng)
                else:
                    loss = model.loss(x, y, gap, reset)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite detail head loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                steps += 1
                points += len(x)
                losses.append(float(loss.detach()))
            if points != len(arrays['hidden']):
                raise ValueError('Incomplete fixed TRAIN point coverage')
            row = dict(epoch=epoch, optimizer_steps=steps, trips=count, points=points,
                       mean_update_loss=float(np.mean(losses)), seconds=time.monotonic() - started)
            journal.write(json.dumps(row) + '\n')
            journal.flush()
            print(json.dumps(dict(head=kind, **row)), flush=True)
    if steps != EPOCHS * math.ceil(count / BATCH_TRIPS):
        raise ValueError('Detail training budget changed')
    return steps


def metric_values(result):
    p = result['proposed']
    return dict(lateral=p['signed_lateral_wasserstein_m'], pr=p['pr_wasserstein_unrounded_m'],
                acf1=p['acf_absolute_error']['1'], mean_rmse=result['mean_gps_rmse_m'],
                speed=p['physical']['speed_js_all_trips_extended'],
                stop=p['physical']['longest_stop_js_all_trips_extended'])


def compare(old, new, improve, protect):
    def relative(k):
        a, b = old[k], new[k]
        if a is None or b is None:
            return None
        return (b - a) / max(abs(a), 1e-9)
    delta = {k: relative(k) for k in (*improve, *protect)}
    verdicts = {}
    for k in improve:
        verdicts[k] = delta[k] is not None and old[k] > 0 and delta[k] <= -.05
    for k in protect:
        verdicts[k] = delta[k] is not None and delta[k] <= .05
    return dict(relative_change=delta, criteria=verdicts, passed=all(verdicts.values()))


def paired_gates(metrics):
    base = metrics['regression']['frozen_cartesian_baseline']
    if not all(x['frozen_cartesian_baseline'] == base and x['trips'] == metrics['regression']['trips']
               and x['points'] == metrics['regression']['points'] for x in metrics.values()):
        raise ValueError('Detail heads did not score the same original baseline and support')
    v = {k: metric_values(x) for k, x in metrics.items()}
    gaussian = compare(v['regression'], v['gaussian'], ('lateral', 'pr'), ('mean_rmse',))
    ar1 = compare(v['gaussian'], v['ar1'], ('acf1',), ('lateral', 'pr', 'mean_rmse'))
    flow = compare(v['ar1'], v['flow'], ('acf1',), ('lateral', 'pr', 'speed', 'stop', 'mean_rmse'))
    return dict(gaussian_vs_regression=gaussian, ar1_vs_gaussian=ar1, flow_vs_ar1=flow,
                ar1_chain_passed=gaussian['passed'] and ar1['passed'],
                scope='Predefined matched oracle screening. Generation-token transfer requires separate VAL.')


def run_head(kind, folder, data, trunk, roads, scale, common):
    folder.mkdir(exist_ok=False)
    record = dict(common, kind='stage3_e_detail_pilot10_head', head=kind,
                  output=str(folder), started_utc=utcnow(), status='running', phase='fit')
    started = time.monotonic()
    dump_json(folder / 'run.json', record)
    try:
        model = FlowHead(trunk['weight'].shape[1]) if kind == 'flow' else LocalHead(kind, trunk)
        record['trainable_parameters'] = sum(p.numel() for p in model.parameters())
        record['optimizer_steps'] = fit(model, kind, data['train'], folder)
        checkpoint = folder / 'head.pt'
        torch.save(dict(head=kind, state=model.state_dict(), config=common), checkpoint)
        record.update(phase='score_validation', checkpoint_sha256=sha256(checkpoint))
        dump_json(folder / 'run.json', record)
        metrics, sampled, mean = evaluate(model, data['validation'], roads, common['city'], scale)
        dump_json(folder / 'metrics.json', metrics)
        np.savez(folder / 'validation_outputs.npz', point_offsets=data['validation'][1],
                 gps_sample=sampled, gps_mean=mean)
        record.update(status='completed', phase='completed')
        print(json.dumps(dict(head=kind, **metric_values(metrics))), flush=True)
        return metrics
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=utcnow(), elapsed_seconds=time.monotonic() - started)
        record['output_sha256'] = {p.name: sha256(p) for p in folder.iterdir() if p.name != 'run.json'}
        dump_json(folder / 'run.json', record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=('chengdu', 'porto'), required=True)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--features-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--heads', choices=HEADS, nargs='+', default=HEADS)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or len(set(args.heads)) != len(args.heads):
        parser.error('CPU runner requires no visible GPUs and unique heads')
    torch.set_num_threads(1)
    git = revision()
    source_files = set(code_paths(__file__)) | {'third_party/htp/stage3_traj_generation.py',
                                                   'third_party/htp/stage4_evaluation.py'}
    hashes = {name: sha256(ROOT / name) for name in sorted(source_files)}
    out = owned(args.output)
    with cpu_slot():
        out.mkdir(parents=True, exist_ok=False)
        common = dict(city=args.city, source_features=str(owned(args.features)),
            source_features_sha256=args.features_sha256, git_revision=git, source_code_sha256=hashes,
            seed=42, sample_seed=42042, flow_train_seed=42043, flow_mean_seed=42044, offset_scale_m=30.,
            device='cpu', torch_version=torch.__version__, precision='float32', cpu_threads=1, gpu_hours=0,
            heads=args.heads, epochs=EPOCHS, batch_trips=BATCH_TRIPS, tail_retained=True,
            optimizer='AdamW lr=.001 wd=.01 betas=(.9,.999) eps=1e-8 clipping=1 constant; final epoch',
            model_provenance_scope='Own frozen E3-c, oracle source codes, route, native counts and times',
            data_fraction=.1, population_policy=POLICY, test_dispatch_allowed=False,
            formal_hypothesis_result=False, command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
        run = dict(common, kind='stage3_e_detail_pilot10_head_comparison', started_utc=utcnow(),
                   status='running', phase='authenticate_cache', head_runs={})
        dump_json(out / 'run.json', run)
        try:
            data, trunk, roads, source, evidence = authenticated_cache(args.features, args.city, args.features_sha256)
            common.update(counts=source['selected_counts'], model_provenance=source['model_provenance'])
            run.update(common, phase='run_heads', source_sha256=evidence.hashes.copy())
            dump_json(out / 'run.json', run)
            metrics = {}
            for head in args.heads:
                run['active_head'] = head
                dump_json(out / 'run.json', run)
                folder = out / head
                metrics[head] = run_head(head, folder, data, trunk, roads, np.array(source['meter_scale']), common)
                run['head_runs'][head] = dict(path=str(folder), run_sha256=sha256(folder / 'run.json'))
            if set(metrics) == set(HEADS):
                dump_json(out / 'paired_gates.json', paired_gates(metrics))
                run['paired_gates_sha256'] = sha256(out / 'paired_gates.json')
            evidence.recheck()
            if any(sha256(ROOT / name) != digest for name, digest in hashes.items()):
                raise ValueError('Detail trainer files changed during execution')
            run.update(status='completed', phase='completed')
        except BaseException:
            run.update(status='failed', error=traceback.format_exc())
            raise
        finally:
            run.pop('active_head', None)
            run['ended_utc'] = utcnow()
            dump_json(out / 'run.json', run)


if __name__ == '__main__':
    main()
