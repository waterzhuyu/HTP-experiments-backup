"""Compare independent E5 validation scores against the same-city road-only layout."""

import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys

from .common import dump_json, revision, sha256

CITIES = {'chengdu': 2605, 'porto': 2422}
TASKS = {'given_route': 1024, 'destination': 1}
LAYOUTS = ('road_only', 'rule_gap0s', 'rule_gap15s', 'rule_gap30s', 'rule_gap60s')
PORTO_EQUIVALENT = LAYOUTS[1:4]


def require_values(row, **expected):
    wrong = [name for name, value in expected.items() if row.get(name) != value]
    if wrong:
        raise ValueError(f'Unexpected fields in the comparison input: {wrong}')


def read_pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Input fingerprint differs: {path}')
    return json.loads(data)


def number_or_undefined(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Expected a finite number or an explicitly undefined metric')
    return value


def values_for(task, metrics, count):
    if task == 'destination':
        values = metrics['all_trips']
        require_values(values, samples=count)
        return {key: number_or_undefined(values[key])
                for key in ('acc_at_1', 'acc_at_5', 'mean_distance_error_m')}
    require_values(metrics, requested_samples=count, predicted_rows=count)
    decoded = metrics['decoded_samples']
    if type(decoded) is not int or not 0 <= decoded <= count:
        raise ValueError('Invalid GPS coverage denominator')
    if not math.isclose(metrics['valid_generation_coverage'], decoded / count):
        raise ValueError('Decoded count differs from the reported coverage')
    spatial = metrics['spatial']
    physical = metrics['physical']
    htp8 = ('T_Dist', 'S_Dist', 'Radius', 'G_Den', 'G_Pat', 'R_Den', 'R_Pat', 'PR_Dist')
    return {
        'decoded_trips': decoded,
        'valid_generation_coverage': decoded / count,
        'mean_generated_tokens': number_or_undefined(metrics['mean_generated_tokens']),
        **{key: number_or_undefined(spatial['htp8'][key]) for key in htp8},
        'pr_wasserstein_m': number_or_undefined(spatial['additional']['pr_wasserstein_m']),
        **{key: number_or_undefined(physical[key]) for key in ('speed_js_all_trips_extended',
             'longest_stop_js_all_trips_extended', 'point_count_js_all_trips_extended')},
    }


def checked_score(city, layout, task, path, digest):
    run = read_pinned(path / 'run.json', digest)
    count = CITIES[city]
    require_values(run, kind='stage3_e5_pilot10_val', status='completed', mode='score', city=city,
                   layout=layout, task=task, seed=42, split='validation', data_fraction=.1,
                   test_dispatch_allowed=False, sdpa_backend='math', gpu_hours=0,
                   requested_unique_samples=count, max_new_tokens=TASKS[task],
                   gps_decode_executed=task == 'given_route')
    require_values(run['prediction_audit'], rows=count, batches=(count + 15) // 16,
                   all_ids_prefixes_stop_flags_and_journal_verified=True)
    source = run['source_sha256']
    ids_path = Path(run['model_provenance']['population_manifest']) / 'validation_traj_ids.npy'
    inference = run['command'][run['command'].index('--inference') + 1]
    matched = [value for original, value in source.items()
               if original == str(Path(inference) / 'run.json')
               or original.endswith('/' + str(Path(inference) / 'run.json'))]
    if matched != [run['inference_sha256']]:
        raise ValueError(f'Score does not bind one archived inference: {path}')
    metrics_path = path / 'metrics.json'
    metrics = read_pinned(metrics_path, run['metrics_sha256'])
    return dict(score=str(path), score_sha256=digest, metrics_sha256=run['metrics_sha256'],
                inference_sha256=run['inference_sha256'], score_revision=run['git_revision'],
                validation_ids_sha256=source[str(ids_path)], values=values_for(task, metrics, count))


def checked_equivalence(task, path, digest, reference):
    proof = read_pinned(path, digest)
    require_values(proof, kind='stage3_e5_pilot10_equivalent_rule_workpoint', status='completed',
                   mode='publish', city='porto', task=task, seed=42, test_dispatch_allowed=False,
                   reference_layout=PORTO_EQUIVALENT[0], independently_trained_layouts=[PORTO_EQUIVALENT[0]],
                   validation_model_calls=0, sft_updates=0, gpu_hours=0)
    if set(proof['layouts']) != set(PORTO_EQUIVALENT):
        raise ValueError('The archived Porto equivalence has a different layout set')
    shared = proof['shared_workpoint']
    require_values(shared, score_sha256=reference['score_sha256'], metrics_sha256=reference['metrics_sha256'],
                   inference_sha256=reference['inference_sha256'], cap=TASKS[task])
    return dict(path=str(path), sha256=digest, reference_layout=PORTO_EQUIVALENT[0])


def compare(args):
    canonical = {}
    for city, layout, task, path, digest in args.score:
        key = city, layout, task
        if city not in CITIES or layout not in LAYOUTS or task not in TASKS or key in canonical:
            raise ValueError(f'Unexpected or duplicate score key: {key}')
        canonical[key] = checked_score(city, layout, task, Path(path), digest)
    workpoint = getattr(args, 'paired_workpoint', None)
    if workpoint is None:
        expected = set(product(CITIES, ('road_only',) if args.baseline_only else LAYOUTS, TASKS))
    else:
        city, layout, task = workpoint
        if city not in CITIES or layout not in LAYOUTS[1:] or task not in TASKS:
            raise ValueError(f'Invalid E5 workpoint: {workpoint}')
        expected = {(city, 'road_only', task), (city, layout, task)}
    equivalents = {}
    for task, path, digest in args.porto_equivalence:
        if args.baseline_only or workpoint is not None or task not in TASKS or task in equivalents:
            raise ValueError(f'Unexpected or duplicate Porto equivalence: {task}')
        reference = canonical['porto', PORTO_EQUIVALENT[0], task]
        equivalents[task] = checked_equivalence(task, Path(path), digest, reference)
        for layout in PORTO_EQUIVALENT[1:]:
            key = 'porto', layout, task
            if key in canonical:
                raise ValueError(f'Both an independent score and a shared workpoint were supplied: {key}')
            canonical[key] = dict(reference, score_origin='certified_shared_workpoint',
                                  equivalence=equivalents[task])
    if set(canonical) != expected:
        raise ValueError(f'Incomplete or unexpected E5 matrix: {sorted(expected ^ set(canonical))}')
    results = {}
    for city, layout, task in sorted(expected):
        entry = canonical[city, layout, task]
        baseline = canonical[city, 'road_only', task]
        if entry['validation_ids_sha256'] != baseline['validation_ids_sha256']:
            raise ValueError(f'Different frozen trajectory IDs for {city}/{layout}/{task}')
        if (workpoint is None and entry['validation_ids_sha256'] !=
                canonical[city, 'road_only', 'given_route']['validation_ids_sha256']):
            raise ValueError(f'Validation populations differ between tasks for {city}')
        values = entry['values']
        delta = {name: value - baseline['values'][name]
                 if value is not None and baseline['values'][name] is not None else None
                 for name, value in values.items()}
        results.setdefault(city, {}).setdefault(task, {})[layout] = dict(entry, delta_from_road_only=delta)
    return dict(results=results, number_of_rows=len(canonical),
                independently_scored_workpoints=sum('score_origin' not in item for item in canonical.values()),
                porto_equivalence=equivalents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', nargs=5, action='append', required=True,
                        metavar=('CITY', 'LAYOUT', 'TASK', 'SCORE_DIR', 'RUN_SHA256'))
    parser.add_argument('--porto-equivalence', nargs=3, action='append', default=[],
                        metavar=('TASK', 'PUBLISHED_JSON', 'SHA256'))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--baseline-only', action='store_true')
    scope.add_argument('--paired-workpoint', nargs=3, metavar=('CITY', 'LAYOUT', 'TASK'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('This comparison requires CPU-only visibility')
    result = compare(args)
    mode = 'baseline_audit' if args.baseline_only else 'full_comparison'
    if args.paired_workpoint:
        mode = 'paired_workpoint'
    record = dict(kind='stage3_e5_pilot10_downstream_compare', status='completed',
                  mode=mode, seed=42, data_fraction=.1,
                  split='validation', test_dispatch_allowed=False, gpu_hours=0, validation_model_calls=0,
                  git_revision=revision(), comparison_code_sha256=sha256(Path(__file__)),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  comparison_policy='Report signed differences in the original units and fixed full denominators.',
                  **result)
    with args.output.open('x'):
        pass
    dump_json(args.output, record)


if __name__ == '__main__':
    main()
