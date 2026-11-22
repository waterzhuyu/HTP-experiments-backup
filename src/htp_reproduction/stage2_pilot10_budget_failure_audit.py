"""Attribute matched-token replay coverage losses to paired, archived validation rows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_h2_review import LAYOUTS, ROWS, SCOPE, checked, generated
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import SOURCES, required
from .stage3_e5_pilot10_training import code_paths, verify_code


KIND = 'stage2_pilot10_budget_failure_audit'
FIELDS = ('traj_id', 'status', 'failure_reason', 'generated_tokens', 'stopped_on_eos', 'hit_generation_cap')


def read_rows(shards, evidence, parent, population):
    rows = []
    for i, shard in enumerate(shards):
        path = parent / f'chunk_{i:06d}.parquet'
        if owned(shard['path']) != path:
            raise ValueError('Decoded shard moved outside its declared directory')
        evidence.check(path, shard['sha256'])
        table = pq.read_table(path, columns=list(FIELDS))
        if table.num_rows != shard['rows']:
            raise ValueError('Decoded shard count differs from its receipt')
        rows.extend(table.to_pylist())
    if [row['traj_id'] for row in rows] != population:
        raise ValueError('Full canonical ordered VAL requests required before comparison')
    for row in rows:
        if (row['status'] not in ('decoded', 'invalid_generation')
                or (row['status'] == 'decoded') != (row['failure_reason'] is None)
                or type(row['generated_tokens']) is not int or row['generated_tokens'] < 1
                or type(row['stopped_on_eos']) is not bool or type(row['hit_generation_cap']) is not bool
                or (row['stopped_on_eos'] and row['hit_generation_cap'])):
            raise ValueError('Invalid decoded validation status or token accounting')
    return rows


def paired(full, replay):
    transitions, failures = Counter(), Counter()
    clipped = 0
    for original, budget in zip(full, replay, strict=True):
        if original['traj_id'] != budget['traj_id'] or budget['generated_tokens'] > original['generated_tokens']:
            raise ValueError('Replay must preserve the same request and can only shorten its original stream')
        shortened = budget['generated_tokens'] < original['generated_tokens']
        clipped += shortened
        if not shortened and original != budget:
            raise ValueError('Unchanged token streams produced an inconsistent decode receipt')
        if shortened and (budget['stopped_on_eos'] or not budget['hit_generation_cap']):
            raise ValueError('Shortened token stream must have the original no-EOS cap semantics')
        transitions[original['status'], budget['status'], shortened] += 1
        if original['status'] == 'decoded' and budget['status'] == 'invalid_generation':
            failures[budget['failure_reason']] += 1
    return dict(clipped_requests=clipped,
                original_decoded=sum(row['status'] == 'decoded' for row in full),
                replay_decoded=sum(row['status'] == 'decoded' for row in replay),
                original_failures=dict(Counter(row['failure_reason'] for row in full if row['failure_reason'])),
                newly_failed_reasons=dict(failures),
                transitions=[dict(original=key[0], replay=key[1], shortened=key[2], requests=count)
                             for key, count in sorted(transitions.items())])


def original(city, layout, score_dir, fingerprint, evidence):
    score_dir = owned(score_dir)
    score = checked(score_dir / 'run.json', fingerprint, evidence)
    required(score, dict(**SCOPE, kind='stage2_pilot10_portable_score', city=city, variant=layout, task='given_route'))
    verify_code(score, evidence, paths=SOURCES)
    metrics = checked(score_dir / 'metrics.json', score['metrics_sha256'], evidence)
    if metrics != score['metrics'] or metrics['requested_samples'] != ROWS[city]:
        raise ValueError('Original score metrics or full VAL denominator differ')
    decode_dir = score_dir.parent / score['source_decode_id']
    if not decode_dir.is_relative_to(score_dir.parent) or not decode_dir.parent == score_dir.parent:
        raise ValueError('Expected a sibling verified original decode')
    decode = checked(decode_dir / 'run.json', score['source_decode_run_sha256'], evidence)
    required(decode, dict(**SCOPE, kind='stage2_pilot10_portable_decode', city=city, variant=layout,
                          task='given_route', completed_samples=ROWS[city], decoded_samples=metrics['decoded_samples'],
                          inference_run=score['inference_run'], source_inference_run_sha256=score['source_inference_run_sha256']))
    model = score['model_provenance']
    root = owned(model['population_manifest'])
    population = checked(root / 'run.json', model['population_manifest_sha256'], evidence)
    required(population, dict(kind='stage234_pilot10_population', status='completed', city=city, seed=42))
    ids_path = root / 'validation_traj_ids.npy'
    digest = population['output_sha256'][ids_path.name]
    evidence.check(ids_path, digest)
    ids = np.load(ids_path, allow_pickle=False)
    if ids.shape != (ROWS[city],) or ids.dtype.kind not in 'iu' or (np.diff(ids) <= 0).any():
        raise ValueError('Expected the original frozen canonical VAL IDs')
    rows = read_rows(decode['shards'], evidence, decode_dir / 'predictions', ids.tolist())
    return score, rows, ids.tolist(), digest


def audit(args, evidence):
    budgets = {city: (folder, digest) for city, folder, digest in args.budget}
    originals = {(city, layout): (path, digest) for city, layout, path, digest in args.original}
    if (len(args.budget) != len(budgets) or set(budgets) != set(ROWS)
            or len(args.original) != len(originals)
            or set(originals) != {(city, layout) for city in ROWS for layout in LAYOUTS}):
        raise ValueError('Provide two complete common-budget and six original score receipts')
    cities = {}
    for city, (folder, digest) in budgets.items():
        review = generated(city, folder, digest, evidence)
        budget = owned(folder)
        budget_run = checked(budget / 'run.json', digest, evidence)
        report = checked(budget / 'metrics.json', budget_run['metrics_sha256'], evidence)
        arms = {}
        per_city_ids = set()
        for layout in LAYOUTS:
            score, full, ids, ids_sha = original(city, layout, *originals[city, layout], evidence)
            per_city_ids.add(ids_sha)
            arm = report['arms'][layout]
            proof = review['layout_metrics'][layout]
            inference = owned(score['inference_run'])
            if (owned(arm['inference_run']) != inference
                    or budget_run['source_sha256'][str(inference / 'run.json')] != score['source_inference_run_sha256']):
                raise ValueError('Original and replay must come from the exact same stochastic run')
            replay = read_rows(arm['decoded_shards'], evidence, budget / layout, ids)
            result = paired(full, replay)
            original_tokens = sum(row['generated_tokens'] for row in full)
            replay_tokens = sum(row['generated_tokens'] for row in replay)
            if (result['original_decoded'] != score['metrics']['decoded_samples']
                    or result['replay_decoded'] != proof['decoded'] or result['clipped_requests'] != proof['clipped']
                    or original_tokens != arm['original_emitted_tokens']
                    or replay_tokens != review['emitted_token_budget']):
                raise ValueError('Row-level results differ from the independently scored outputs or budget')
            result.update(original_emitted_tokens=original_tokens, replay_emitted_tokens=replay_tokens,
                          original_mean_tokens_per_trip=original_tokens / ROWS[city],
                          replay_mean_tokens_per_trip=replay_tokens / ROWS[city],
                          original_mean_inference_seconds_per_trip=score['mean_inference_seconds_per_trip'],
                          inference_run=str(inference), validation_ids_sha256=ids_sha)
            arms[layout] = result
        if len(per_city_ids) != 1:
            raise ValueError('The three layouts require one frozen city validation split')
        cities[city] = dict(requested=ROWS[city], common_prefix_tokens=review['shared_prefix_tokens'],
                            replay_emitted_token_budget=review['emitted_token_budget'], arms=arms)
    return cities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget', action='append', nargs=3, required=True, metavar=('CITY', 'DIR', 'SHA256'))
    parser.add_argument('--original', action='append', nargs=4, required=True, metavar=('CITY', 'LAYOUT', 'DIR', 'SHA256'))
    parser.add_argument('--output', type=owned, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('The original- and replay-budget pairing is CPU only')
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = revision()
    code = {p: sha256(ROOT / p) for p in code_paths(__file__)}
    evidence = Evidence()
    started = datetime.now(timezone.utc).isoformat()
    cities = audit(args, evidence)
    evidence.recheck()
    if any(sha256(ROOT / p) != h for p, h in code.items()):
        raise ValueError('Budget attribution source changed during review')
    dump_json(args.output, dict(kind=KIND, status='completed', split='validation', task='given_route',
        data_fraction=.1, seed=42, test_dispatch_allowed=False, gpu_hours=0, new_model_calls=0,
        formal_hypothesis_result=False, git_revision=commit,
        scope='Paired original and shortened stochastic outputs; original runtime is an observed quantity.',
        cities=cities, source_code_sha256=code, source_sha256=evidence.hashes,
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
        started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
