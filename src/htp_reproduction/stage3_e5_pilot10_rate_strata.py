"""Compare archived native E5 reconstructions on the same trips and target-token rates."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import sys

import numpy as np

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_h2_review import checked
from .stage3_e5_pilot10_cost import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage3_e5_pilot10_reconstruction as reconstruction


KIND = 'stage3_e5_pilot10_rate_strata'
CITIES = {'chengdu': 2605, 'porto': 2422}
LAYOUTS = ('road_only', 'rule_gap0s', 'rule_gap15s', 'rule_gap30s')
DISTORTION = ('gps', 's', 'l')


def read_artifact(city, layout, folder, fingerprint, evidence):
    folder = owned(folder)
    run = checked(folder / 'run.json', fingerprint, evidence)
    scope = dict(kind='e5_pilot10_native_validation_reconstruction', city=city, layout=layout, seed=42,
                 status='completed', phase='completed', split='validation', gpu_hours=0,
                 expected_samples=CITIES[city], processed_samples=CITIES[city],
                 data_fraction=.1, formal_hypothesis_result=False, actual_budget_matched=False,
                 gps_support='ORACLE true native point counts and full route')
    if any(run.get(key) != value for key, value in scope.items()):
        raise ValueError('Expected the full, independently scored native frozen reconstruction')
    sources = sorted(set(code_paths(reconstruction.__file__) + ['third_party/htp/stage3_traj_generation.py']))
    verify_code(run, evidence, paths=sources)
    provenance = run['model_provenance']
    if (provenance['test_dispatch_allowed'] is not False or provenance['epochs_verified'] != 100
            or provenance['final_state_equals_epoch100'] is not True):
        raise ValueError('Native scores require their original completed 100-epoch model')
    population = owned(provenance['population_manifest'])
    record = checked(population / 'run.json', provenance['population_manifest_sha256'], evidence)
    if record['status'] != 'completed' or record['city'] != city or record['seed'] != 42:
        raise ValueError('Native reconstruction used a different frozen population')
    ids = population / 'validation_traj_ids.npy'
    evidence.check(ids, record['output_sha256'][ids.name])
    canonical = np.load(ids, allow_pickle=False)
    if (canonical.shape != (CITIES[city],) or canonical.dtype.kind not in 'iu'
            or (np.diff(canonical) <= 0).any()):
        raise ValueError('Expected all unique canonical VAL trip IDs')
    ledger = folder / 'per_trip.jsonl'
    evidence.check(ledger, run['per_trip_sha256'])
    with ledger.open() as stream:
        rows = [json.loads(line) for line in stream]
    if [row['traj_id'] for row in rows] != canonical.tolist():
        raise ValueError('Per-trip ledger differs from canonical VAL identity')
    for row in rows:
        if (any(type(row[k]) is not int or row[k] < 1 for k in ('points', 'target_tokens', 'rq_tuples'))
                or any(not math.isfinite(row[f'{dim}_mse_m2']) or row[f'{dim}_mse_m2'] < 0 for dim in DISTORTION)):
            raise ValueError('Finite aligned reconstruction supports and nonnegative MSE are required')
    aggregate = summarize(rows)
    metrics = run['metrics']
    measured = (aggregate['gps_rmse_m'], aggregate['s_rmse_m'], aggregate['l_rmse_m'])
    expected = (metrics['gps']['rmse_m'], metrics['s_rmse_m'], metrics['l_rmse_m'])
    if (aggregate['points'] != metrics['gps']['points'] or aggregate['tokens'] != metrics['total_target_tokens']
            or not all(math.isclose(x, y, rel_tol=1e-12) for x, y in zip(measured, expected, strict=True))):
        raise ValueError('Per-trip ledger no longer reproduces the sealed point-weighted metrics')
    return rows, provenance['checkpoint_sha256']


def summarize(rows):
    points = sum(row['points'] for row in rows)
    tokens = sum(row['target_tokens'] for row in rows)
    return dict(trips=len(rows), points=points, tokens=tokens, tokens_per_trip=tokens / len(rows),
                **{f'{dim}_rmse_m': math.sqrt(math.fsum(row['points'] * row[f'{dim}_mse_m2'] for row in rows) / points)
                   for dim in DISTORTION})


def summarize_pairs(pairs):
    if not pairs:
        return None
    baseline, rule = (summarize(list(rows)) for rows in zip(*pairs, strict=True))
    deltas = [test['gps_mse_m2'] - ref['gps_mse_m2'] for ref, test in pairs]
    return dict(baseline=baseline, rule=rule,
                gps_rmse_delta_m=rule['gps_rmse_m'] - baseline['gps_rmse_m'],
                gps_rmse_relative_change=rule['gps_rmse_m'] / baseline['gps_rmse_m'] - 1.,
                gps_error_lower_trips=sum(delta < 0 for delta in deltas),
                gps_error_equal_trips=sum(delta == 0 for delta in deltas),
                gps_error_higher_trips=sum(delta > 0 for delta in deltas))


def paired(baseline, rule):
    all_trips = list(zip(baseline, rule, strict=True))
    same, extra = [], []
    for ref, test in all_trips:
        delta = test['rq_tuples'] - ref['rq_tuples']
        if (ref['traj_id'] != test['traj_id'] or ref['points'] != test['points'] or delta < 0
                or test['target_tokens'] - ref['target_tokens'] != 5 * delta):
            raise ValueError('Each added rule split must keep original points and contribute five target tokens')
        (same if delta == 0 else extra).append((ref, test))
    return dict(all_trips=summarize_pairs(all_trips), equal_target_tokens=summarize_pairs(same),
                extra_target_tokens=summarize_pairs(extra))


def execute(args, evidence):
    entries = {(city, layout): (path, digest) for city, layout, path, digest in args.source}
    if len(entries) != len(args.source) or set(entries) != {(city, layout) for city in CITIES for layout in LAYOUTS}:
        raise ValueError('Provide the eight distinct city/layout native score receipts')
    result = {}
    for city in CITIES:
        arms = {layout: read_artifact(city, layout, *entries[city, layout], evidence) for layout in LAYOUTS}
        base, base_sha = arms['road_only']
        first, first_sha = arms['rule_gap0s']
        result[city] = dict(trips=len(base), road_only_checkpoint_sha256=base_sha,
            rules={layout: dict(checkpoint_sha256=arms[layout][1], **paired(base, arms[layout][0]))
                   for layout in LAYOUTS[1:]},
            all_rule_checkpoints_identical=all(arms[layout][1] == first_sha for layout in LAYOUTS[1:]),
            all_rule_per_trip_rows_identical=all(arms[layout][0] == first for layout in LAYOUTS[1:]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', nargs=4, action='append', required=True, metavar=('CITY', 'LAYOUT', 'DIR', 'SHA256'))
    p.add_argument('--output', type=owned, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Native reconstruction pairing is CPU only')
    if a.output.exists():
        raise FileExistsError(a.output)
    git = revision()
    code = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    evidence = Evidence()
    start = datetime.now(timezone.utc).isoformat()
    cities = execute(a, evidence)
    evidence.recheck()
    if any(sha256(ROOT / name) != digest for name, digest in code.items()):
        raise ValueError('Native evaluation source changed during pairing')
    dump_json(a.output, dict(kind=KIND, status='completed', seed=42, split='validation', data_fraction=.1,
        eval_scope='Identical native trip and point counts; matched target-token stratum uses only token-count equality.',
        gps_support='ORACLE true native point counts and full route', formal_hypothesis_result=False,
        gpu_hours=0, new_model_calls=0, test_dispatch_allowed=False, cities=cities,
        source_sha256=evidence.hashes, source_code_sha256=code, git_revision=git, started_utc=start,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]]))


if __name__ == '__main__':
    main()
