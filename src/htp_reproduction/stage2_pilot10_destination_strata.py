"""Audit paired pilot10 destination errors by fixed TRAIN target frequency."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import CITY_COUNTS, Evidence
from .stage2_destination import DestinationMetrics, DestinationTargets
from .stage2_inference_core import DESTINATION_SCHEMA
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import SOURCES as SCORE_SOURCES, required
from .stage2_pilot10_task_corpus import verify_code
from .stage234_pilot10 import POLICY, SPLITS
from .stage3_e5_pilot10_training import code_paths


VARIANTS = ('E3-a', 'E3-b', 'E3-c')
FREQUENCY_BINS = (('0', 0, 0), ('1–4', 1, 4), ('5–19', 5, 19), ('20+', 20, None))


def load_receipt(variant, path, digest, city, evidence):
    score_path = owned(path) / 'run.json'
    evidence.check(score_path, digest)
    score = json.loads(score_path.read_bytes())
    required(score, dict(status='completed', variant=variant, city=city, task='destination',
                         seed=42, split='validation', data_fraction=0.1, population_policy=POLICY,
                         test_dispatch_allowed=False))
    verify_code(score, evidence, SCORE_SOURCES)
    metrics_path = score_path.with_name('metrics.json')
    evidence.check(metrics_path, score['metrics_sha256'])
    if json.loads(metrics_path.read_bytes()) != score['metrics']:
        raise ValueError('Scoring receipt and metrics disagree')

    inference_path = owned(score['inference_run']) / 'run.json'
    evidence.check(inference_path, score['source_inference_run_sha256'])
    inferred = json.loads(inference_path.read_bytes())
    requested = CITY_COUNTS[city]['validation'] // 10
    required(inferred, dict(kind='stage2_pilot10_portable_inference', status='completed',
                            variant=variant, city=city, task='destination', seed=42,
                            split='validation', test_dispatch_allowed=False,
                            selected_unique_coverage=True, completed_samples=requested))
    if score['prediction_audit']['rows'] != requested or not score['prediction_audit']['all_ids_prefixes_stop_flags_and_journal_verified']:
        raise ValueError('Complete scored prediction audit required')
    return score, inferred


def bound_input(evidence, score, path, digest=None):
    verified = score['source_sha256'][str(path)]
    if digest is not None and digest != verified:
        raise ValueError('Input SHA differs from completed score')
    evidence.check(path, verified)
    return verified


def read_labels(evidence, city, receipts):
    _, first = receipts[0]
    manifest = owned(first['expected_inputs']['population_manifest'])
    labels = owned(first['expected_inputs']['labels'])
    shared = [manifest / 'run.json', labels / 'run.json', labels / 'road_midpoints_lonlat.npy']
    for split in SPLITS:
        shared += [manifest / f'{split}_traj_ids.npy', labels / f'{split}_labels.npz']
    for score, inferred in receipts:
        if (owned(inferred['expected_inputs']['population_manifest']) != manifest
                or owned(inferred['expected_inputs']['labels']) != labels):
            raise ValueError('Three arms need identical population and label sources')
        for path in shared:
            bound_input(evidence, score, path)
    population = json.loads((manifest / 'run.json').read_bytes())
    record = json.loads((labels / 'run.json').read_bytes())
    required(population, dict(kind='stage234_pilot10_population', status='completed',
                              city=city, policy=POLICY, fraction=0.1, seed=42, test_dispatch_allowed=False))
    required(record, dict(kind='stage2_full_destination_labels', status='completed',
                          city=city, seed=42, counts=CITY_COUNTS[city]))
    reps = np.load(labels / 'road_midpoints_lonlat.npy', allow_pickle=False)
    if reps.shape != (record['num_roads'], 2):
        raise ValueError('Complete map road midpoints required')
    selected = {}
    for split in SPLITS:
        ids = np.load(manifest / f'{split}_traj_ids.npy', allow_pickle=False)
        with np.load(labels / f'{split}_labels.npz', allow_pickle=False) as f:
            index = np.searchsorted(f['traj_ids'], ids)
            if len(ids) != CITY_COUNTS[city][split] // 10 or not np.array_equal(f['traj_ids'][index], ids):
                raise ValueError('Destination labels do not cover the fixed split')
            selected[split] = DestinationTargets(split, ids, f['road_ids'][index], f['lonlat'][index]).validate(len(reps))
    counts = np.bincount(selected['train'].road_ids, minlength=len(reps))
    targets = selected['validation']
    return targets, reps, counts[targets.road_ids]


def joined_predictions(evidence, score, inferred, targets, reps):
    metrics = DestinationMetrics(targets, reps)
    predictions = []
    source = owned(score['inference_run'])
    for shard in inferred['shards']:
        path = owned(shard['path'])
        if not path.is_relative_to(source / 'predictions'):
            raise ValueError('Prediction shard does not belong to the inference run')
        bound_input(evidence, score, path, inferred['output_sha256'][str(path.relative_to(source))])
        table = pq.read_table(path)
        if table.schema != DESTINATION_SCHEMA or table.num_rows != shard['rows']:
            raise ValueError('Prediction schema or shard size differs')
        ids = table['traj_id'].to_pylist()
        top5 = table['top_road_ids'].to_pylist()
        matched = np.array([x == 'matched' for x in table['match_status'].to_pylist()])
        metrics.update(ids, top5, matched_input=matched)
        predictions.extend(zip(ids, (x[0] for x in top5), strict=True))
    if [t for t, _ in predictions] != targets.traj_ids.tolist():
        raise ValueError('Canonical VAL order changed')
    if metrics.finalize()['all_trips'] != score['metrics']['all_trips']:
        raise ValueError('Recomputed destination metrics differ from terminal scores')
    return metrics, np.asarray([road for _, road in predictions], dtype=np.int64)


def summarize(joined, mask, baseline):
    metrics, top1 = joined
    hits = metrics.hit1[mask]
    counts = Counter(top1[mask])
    mode_id, mode_count = counts.most_common(1)[0]
    base_hits = baseline.hit1[mask]
    return dict(acc_at_1=float(hits.mean()), acc_at_5=float(metrics.hit5[mask].mean()),
                mean_distance_error_m=float(metrics.distance[mask].mean()),
                distinct_top1_roads=len(counts), modal_top1_road=int(mode_id),
                modal_top1_count=mode_count, modal_top1_share=mode_count / len(hits),
                correct_only_this_arm=int(np.sum(hits & ~base_hits)),
                correct_only_e3a=int(np.sum(base_hits & ~hits)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', required=True, choices=sorted(CITY_COUNTS))
    parser.add_argument('--score', required=True, action='append', nargs=3,
                        metavar=('VARIANT', 'PATH', 'RUN_SHA256'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or sorted(x[0] for x in args.score) != list(VARIANTS):
        parser.error('Use CPU and provide one exact scored run for each E3 arm')
    out = owned(args.output)
    git = revision()
    out.mkdir(parents=True, exist_ok=False)
    evidence = Evidence()
    code = {path: sha256(ROOT / path) for path in code_paths(__file__)}
    result = dict(kind='stage2_pilot10_destination_strata', status='running', city=args.city,
                  seed=42, split='validation', data_fraction=0.1, gpu_hours=0,
                  test_dispatch_allowed=False, formal_hypothesis_result=False,
                  git_revision=git, source_code_sha256=code,
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out / 'run.json', result)
    try:
        receipts = [load_receipt(*spec, args.city, evidence) for spec in sorted(args.score)]
        targets, reps, frequency = read_labels(evidence, args.city, receipts)
        joined = {variant: joined_predictions(evidence, *receipt, targets, reps)
                  for variant, receipt in zip(VARIANTS, receipts, strict=True)}
        if any(score['train_unseen_target_rows'] != int(np.count_nonzero(frequency == 0)) for score, _ in receipts):
            raise ValueError('TRAIN-only endpoint support differs from score')
        masks = {'all': np.ones(len(frequency), dtype=bool)}
        for name, low, high in FREQUENCY_BINS:
            masks[name] = (frequency >= low) & (frequency <= high if high is not None else True)
        results = {name: dict(samples=int(mask.sum()),
                             distinct_reference_roads=len(np.unique(targets.road_ids[mask])),
                             arms={variant: summarize(data, mask, joined['E3-a'][0])
                                   for variant, data in joined.items()} if mask.any() else {})
                   for name, mask in masks.items()}
        evidence.recheck()
        if any(sha256(ROOT / path) != digest for path, digest in code.items()):
            raise ValueError('Destination diagnostic source changed')
        report = dict(strata=results, frequency_source='Counts of the true destination road on selected TRAIN only',
                      scope='Paired descriptive analysis of completed VAL predictions, with no new fitting or model calls')
        dump_json(out / 'metrics.json', report)
        result.update(status='completed', rows=len(frequency), metrics_sha256=sha256(out / 'metrics.json'),
                      source_sha256=evidence.hashes)
    except BaseException as error:
        result.update(status='failed', error=repr(error))
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', result)


if __name__ == '__main__':
    main()
