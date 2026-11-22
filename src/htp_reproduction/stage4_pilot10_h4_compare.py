"""Pair all three H4 ratios against their corresponding single-side controls."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ARMS
from .stage4_pilot10_val_inference import BATCH_SIZE, GENERATE


JOINT = ('joint_1_1', 'joint_2_1', 'joint_1_2')
HTP_LOWER = ('T_Dist', 'S_Dist', 'Radius', 'PR_Dist')
HTP_HIGHER = ('G_Den', 'G_Pat', 'R_Den', 'R_Pat')
RELATIVE_LIMIT = .03


def htp_error(spatial):
    htp = spatial['htp8']
    values = [htp[k] for k in HTP_LOWER + HTP_HIGHER]
    if any(x is None for x in values):
        return None
    if any(not math.isfinite(x) for x in values):
        raise ValueError('Finite HTP metrics or an explicit absent GPS metric required')
    return (sum(htp[k] for k in HTP_LOWER) + sum(1. - htp[k] for k in HTP_HIGHER)) / 8.


def generation_vector(metrics, task):
    g = metrics[task] if task == 'given_route' else metrics[task]['gps_quality']
    values = {'htp_error_E': (htp_error(g['spatial']), False),
              'valid_generation_coverage': (g['valid_generation_coverage'], True),
              'pr_wasserstein_m': (g['spatial']['additional']['pr_wasserstein_m'], False)}
    values.update({k: (g['spatial']['htp8'][k], k in HTP_HIGHER) for k in HTP_LOWER + HTP_HIGHER})
    physical = ('speed_js_all_trips_extended', 'longest_stop_js_all_trips_extended',
                'point_count_js_all_trips_extended')
    values.update({k: (g['physical'][k], False) for k in physical})
    if task == 'origin_destination':
        topo = metrics[task]['topology_and_road_conditions']['rates']
        values.update({k: (v, True) for k, v in topo.items()})
    return values


def understanding_vectors(metrics):
    dest = metrics['destination']['all_trips']
    road = metrics['next_road']['has_next_road']
    return dict(
        destination=dict(acc_at_1=(dest['acc_at_1'], True), acc_at_5=(dest['acc_at_5'], True),
                         mean_distance_error_m=(dest['mean_distance_error_m'], False)),
        next_road=dict(acc_at_1=(road['acc_at_1'], True), acc_at_5=(road['acc_at_5'], True)),
        **{t: dict(macro_f1=(metrics[t]['macro_f1'], True), accuracy=(metrics[t]['accuracy'], True))
           for t in ('travel_type', 'congestion', 'abnormal_stop')})


def differences(baseline, joint):
    if set(baseline) != set(joint):
        raise ValueError('Each side must report the same complete metric set')
    result = {}
    for name, (control, higher) in baseline.items():
        actual, same_direction = joint[name]
        if higher != same_direction or any(x is not None and not math.isfinite(x) for x in (control, actual)):
            raise ValueError('Finite and consistently oriented paired metrics required')
        change = None if actual is None or control is None else (actual - control) * (1 if higher else -1)
        if change is None:
            relative = None
        elif name == 'htp_error_E':
            relative = change / max(abs(control), 1e-6)
        else:
            relative = change / abs(control) if control else None
        result[name] = dict(control=control, joint=actual, higher_is_better=higher, signed_improvement=change,
                            relative_improvement=relative,
                            exceeds_three_percent_drop=None if relative is None else relative < -RELATIVE_LIMIT)
    return result


def read_score(path, digest, kind, module, evidence):
    path = owned(path)
    evidence.check(path, digest)
    r = evidence.record(path)
    if (r.get('kind') != kind or r.get('status') != 'completed' or r.get('seed') != 42
            or r.get('split') != 'validation' or r.get('test_dispatch_allowed') is not False):
        raise ValueError('Completed frozen VAL score from the declared evaluator required')
    verify_code(r, evidence, paths=code_paths(ROOT / 'src/htp_reproduction' / module))
    return r


def read_arm(paths, evidence):
    g_path, g_sha, u_path, u_sha = paths
    g = read_score(g_path, g_sha, 'stage4_pilot10_g_evaluation', 'stage4_pilot10_g_score_run.py', evidence)
    u = read_score(u_path, u_sha, 'stage4_pilot10_u_evaluation', 'stage4_pilot10_u_score_run.py', evidence)
    keys = ('city', 'variant', 'arm', 'inference', 'inference_sha256')
    if any(g[k] != u[k] for k in keys) or g['arm'] not in ARMS:
        raise ValueError('Both sides must score one exact completed H4 inference run')
    source = owned(g['inference']) / 'run.json'
    evidence.check(source, g['inference_sha256'])
    run = evidence.record(source)
    if (any(run[k] != g[k] for k in keys[:3]) or run.get('kind') != 'stage4_pilot10_val_inference'
            or run.get('status') != 'completed' or run.get('gpu_hours', 0) <= 0
            or run['batch_size'] != BATCH_SIZE):
        raise ValueError('Actual canonical, fixed-budget seven-task inference required')
    terminal_path = owned(run['sft_terminal'])
    evidence.check(terminal_path, run['sft_terminal_sha256'])
    terminal = evidence.record(terminal_path)
    if terminal.get('status') != 'passed' or any(terminal[k] != run[k] for k in keys[:3]):
        raise ValueError('H4 result lacks its trained adapter certification')
    train_path = owned(terminal['sft_run']) / 'run.json'
    evidence.check(train_path, terminal['sft_run_sha256'])
    train = evidence.record(train_path)
    if train.get('status') != 'completed' or train['arm'] != run['arm']:
        raise ValueError('Actual completed H4 training run required')
    for task in GENERATE:
        scored = g['metrics'][task] if task == 'given_route' else g['metrics'][task]['gps_quality']
        if scored['requested_samples'] != run['tasks'][task]['rows']:
            raise ValueError('Missing validation requests')
    return g, u, run, train


def arm_cost(inference, train):
    return dict(training_gpu_hours=train['gpu_hours'], inference_gpu_hours=inference['gpu_hours'],
                training_device=train['contract']['device'], inference_device=inference['device'],
                actual_updates=train['optimizer_steps'], trained_target_tokens=train['trained_target_tokens'],
                validation_requests=inference['total_requested_predictions'])


def match_arms(inputs):
    g0, _, r0, t0 = inputs['g_only']
    signatures = ('city', 'variant', 'val_packet','val_packet_sha256', 'val_preflight_sha256', 'fixed_reservation')
    steps = ('train_examples', 'planned_optimizer_steps', 'effective_batch', 'epochs')
    for _, _, r, train in inputs.values():
        if (any(r[k] != r0[k] for k in signatures)
                or any(train['budget'][k] != t0['budget'][k] for k in steps)
                or train['contract']['base_model_sha256'] != t0['contract']['base_model_sha256']
                or train['contract']['config'] != t0['contract']['config']
                or any(train['contract'].get(k) != t0['contract'].get(k)
                       for k in ('backbone_initialization', 'token_initialization', 'continuous_inputs'))
                or train['contract']['packet_sha256'] != t0['contract']['packet_sha256']):
            raise ValueError('Do not pool different tokenizers, plans, checkpoints or optimizer budgets')
    return g0['city'], g0['variant']


def compare(inputs):
    g_control = inputs['g_only'][0]['metrics']
    u_control = understanding_vectors(inputs['u_only'][1]['metrics'])
    ratios = {}
    for arm in JOINT:
        g, u, _, _ = inputs[arm]
        joint_understanding = understanding_vectors(u['metrics'])
        ratios[arm] = dict(
            generation={task: differences(generation_vector(g_control, task), generation_vector(g['metrics'], task))
                        for task in GENERATE},
            understanding={task: differences(metrics, joint_understanding[task])
                           for task, metrics in u_control.items()})
    return ratios


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair', nargs=4, action='append', required=True,
                   metavar=('G_RUN_JSON', 'G_SHA256', 'U_RUN_JSON', 'U_SHA256'))
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Paired result analysis is CPU only')
    output = owned(args.output)
    sources = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_h4_paired_report', status='running', split='validation', seed=42,
             gpu_hours=0, test_dispatch_allowed=False, git_revision=revision(), source_code_sha256=sources,
             started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    with output.open('x') as f:
        json.dump(r, f)
    try:
        evidence = Evidence()
        inputs = {}
        for pair in args.pair:
            arm = read_arm(pair, evidence)
            name = arm[0]['arm']
            if name in inputs:
                raise ValueError('A single evaluated run per H4 arm required')
            inputs[name] = arm
        if set(inputs) != set(ARMS):
            raise ValueError('All five completed arms required; no favorable subset')
        city, variant = match_arms(inputs)
        ratios = compare(inputs)
        r.update(status='completed', city=city, variant=variant,
                 same_inference_hardware=all(x[2]['device'] == inputs['g_only'][2]['device'] for x in inputs.values()),
                 per_arm_cost={k: dict(train_target_tokens=t['trained_target_tokens'], gpu_hours=t['gpu_hours'],
                        validation={task: {m: v[m] for m in ('input_tokens', 'output_tokens', 'inference_seconds')}
                                    for task, v in i['tasks'].items()}) for k, (_, _, i, t) in inputs.items()},
                 deltas=ratios, source_sha256=evidence.hashes,
                 scope='Per-task diagnostics on fixed 10% VAL. Undefined or zero-reference ratios are explicit. '
                       'All cells retained; no automatic cross-task aggregation or formal hypothesis verdict.')
        if any(sha256(ROOT / name) != checksum for name, checksum in sources.items()):
            raise ValueError('Paired evaluation source changed')
        evidence.recheck()
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output, r)


if __name__ == '__main__':
    main()
