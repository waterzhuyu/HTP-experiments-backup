"""Read frozen E3 generation and destination receipts for the H2 promotion decision."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

from . import stage2_pilot10_emitted_token_budget as generation
from . import stage2_pilot10_portable_evaluate as portable
from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code


ROWS = {'chengdu': 2605, 'porto': 2422}
LAYOUTS = ('E3-a', 'E3-b', 'E3-c')
SCOPE = dict(status='completed', split='validation', data_fraction=.1, seed=42, test_dispatch_allowed=False)


def checked(path, expected, evidence):
    evidence.check(path, expected)
    return json.loads(path.read_bytes())


def generated(city, folder, digest, evidence):
    root = owned(folder)
    record = checked(root / 'run.json', digest, evidence)
    portable.required(record, dict(**SCOPE, city=city, kind='stage2_pilot10_emitted_token_budget',
                                 stage='completed', requested=ROWS[city]))
    sources = sorted(set(code_paths(generation.__file__)) | set(generation.SOURCE_EXTRAS))
    verify_code(record, evidence, paths=sources)
    metrics = checked(root / 'metrics.json', record['metrics_sha256'], evidence)
    budget = record['emitted_token_budget']
    portable.required(metrics, dict(matched_emitted_tokens=True, emitted_token_budget=budget,
                                    common_prefix_tokens=record['common_prefix_tokens']))
    if budget <= 0 or set(metrics['arms']) != set(LAYOUTS):
        raise ValueError('All three layouts on one fixed emitted budget required')
    arms = {}
    for layout, arm in metrics['arms'].items():
        portable.required(arm, dict(retained_emitted_tokens=budget))
        scored = arm['metrics']
        count = scored['decoded_samples']
        portable.required(scored, dict(requested_samples=ROWS[city], predicted_rows=ROWS[city],
                                       spatial_full_generated_coverage=count == ROWS[city]))
        if type(count) is not int or not 0 <= count <= ROWS[city]:
            raise ValueError('Invalid decoded denominator')
        arms[layout] = dict(decoded=count, coverage=count / ROWS[city], clipped=arm['budget_clipped_samples'],
                            original_emitted_tokens=arm['original_emitted_tokens'],
                            spatial_full_generated_coverage=scored['spatial_full_generated_coverage'])
    return dict(requested=ROWS[city], emitted_token_budget=budget, shared_prefix_tokens=record['common_prefix_tokens'],
                layout_metrics=arms, evaluation_scope=metrics['scope'], accounting=metrics['accounting'])


def destination(city, layout, folder, digest, evidence):
    root = owned(folder)
    run = checked(root / 'run.json', digest, evidence)
    portable.required(run, dict(**SCOPE, kind='stage2_pilot10_portable_score', task='destination',
                                 city=city, variant=layout, max_new_tokens=1))
    verify_code(run, evidence, paths=portable.SOURCES)
    portable.required(run['prediction_audit'], dict(rows=ROWS[city], all_ids_prefixes_stop_flags_and_journal_verified=True))
    prediction_path = owned(run['inference_run']) / 'run.json'
    prediction = checked(prediction_path, run['source_inference_run_sha256'], evidence)
    portable.required(prediction, dict(**SCOPE, task='destination', city=city, variant=layout,
                                       requested_unique_samples=ROWS[city], selected_unique_coverage=True))
    metrics = checked(root / 'metrics.json', run['metrics_sha256'], evidence)
    if metrics != run['metrics']:
        raise ValueError('Standalone destination metrics differ from the certified receipt')
    scores = metrics['all_trips']
    portable.required(scores, dict(samples=ROWS[city]))
    if not (0 <= scores['acc_at_1'] <= scores['acc_at_5'] <= 1 and scores['mean_distance_error_m'] >= 0):
        raise ValueError('Invalid destination results')
    data = run['model_provenance']
    ids = owned(data['population_manifest']) / 'validation_traj_ids.npy'
    ids_sha = run['source_sha256'][str(ids)]
    evidence.check(ids, ids_sha)
    return scores, (data['population_manifest_sha256'], ids_sha)


def review(args, evidence):
    if sorted(row[0] for row in args.generation) != sorted(ROWS):
        raise ValueError('Each city requires exactly one generation comparison')
    groups = {city: {} for city in ROWS}
    splits = {}
    for city, layout, path, digest in args.destination:
        if city not in ROWS or layout not in LAYOUTS or layout in groups[city]:
            raise ValueError('Each city and layout must have one distinct destination score')
        scores, population = destination(city, layout, path, digest, evidence)
        if population != splits.setdefault(city, population):
            raise ValueError('Destination layouts use different frozen populations')
        groups[city][layout] = scores
    if set(groups['chengdu']) != set(LAYOUTS) or (groups['porto'] and set(groups['porto']) != set(LAYOUTS)):
        raise ValueError('Chengdu requires all three destination scores, and Porto must be complete when supplied')
    comparison = {}
    for city, path, digest in args.generation:
        cell = comparison[city] = dict(generation=generated(city, path, digest, evidence),
                                       destination=groups[city] or None)
        if groups[city]:
            a, c = (groups[city][layout] for layout in ('E3-a', 'E3-c'))
            deltas = cell['e3c_minus_e3a_destination'] = {key: c[key] - a[key] for key in
                      ('acc_at_1', 'acc_at_5', 'mean_distance_error_m')}
            cell['e3c_destination_all_metrics_worse'] = (deltas['acc_at_1'] < 0 and deltas['acc_at_5'] < 0
                                                          and deltas['mean_distance_error_m'] > 0)
    return dict(cities=comparison, all_destination_results_present=all(groups.values()),
                e3c_fails_required_primary_destination=comparison['chengdu']['e3c_destination_all_metrics_worse'],
                downstream_reference='E3-a',
                generation_claim='Output-token replay; keep all failed requests and report actual inference separately.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation', nargs=3, action='append', required=True, metavar=('CITY', 'DIR', 'SHA256'))
    p.add_argument('--destination', nargs=4, action='append', required=True, metavar=('CITY', 'LAYOUT', 'DIR', 'SHA256'))
    p.add_argument('--output', type=owned, required=True)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('CPU only')
    args.output.mkdir(parents=True, exist_ok=False)
    code = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    record = dict(kind='stage2_pilot10_h2_destination_gate_review', status='running', seed=42, data_fraction=.1,
                  split='validation', test_dispatch_allowed=False, gpu_hours=0, git_revision=revision(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat(), source_code_sha256=code)
    output = args.output / 'run.json'
    dump_json(output, record)
    evidence = Evidence()
    try:
        record.update(review(args, evidence), source_sha256=evidence.hashes)
        evidence.recheck()
        if any(sha256(ROOT / name) != digest for name, digest in code.items()):
            raise ValueError('H2 review source changed')
        record['status'] = 'completed'
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output, record)


if __name__ == '__main__':
    main()
