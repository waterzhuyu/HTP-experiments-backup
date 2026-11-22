"""Score existing given-route token streams at exactly equal emitted-token totals."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_generation_decode import EmittedDecoder
from .stage2_generation_decode_run import DECODE_SCHEMA, decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import emitted_tokens, write_prediction_shard
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import PortablePredictions, native_assets, required
from .stage2_pilot10_task_corpus import pin
from .stage3_e5_pilot10_training import code_paths


SEED = 42
VARIANTS = ('E3-a', 'E3-b', 'E3-c')
GENERATION_FIELDS = ('city', 'batch_size', 'sdpa_backend', 'generation_config', 'max_new_tokens',
                     'population_policy', 'transfer_manifest_sha256')
SOURCE_EXTRAS = ('third_party/htp/stage3_traj_generation.py', 'third_party/htp/stage4_evaluation.py')


def equal_share(lengths, budget, ids):
    """Advance every unfinished request once per round until the pool is spent."""
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not len(lengths) or lengths.dtype.kind not in 'iu' or np.any(lengths < 1)
            or len(ids) != len(lengths) or len(set(ids)) != len(ids)
            or type(budget) is not int or not len(lengths) <= budget <= int(lengths.sum())):
        raise ValueError('One positive length per unique request and a feasible budget required')
    low, high = 1, int(lengths.max())
    while low < high:
        mid = (low + high + 1) // 2
        if int(np.minimum(lengths, mid).sum()) <= budget:
            low = mid
        else:
            high = mid - 1
    allocated = np.minimum(lengths, low)
    remainder = budget - int(allocated.sum())
    eligible = np.flatnonzero(lengths > low).tolist()
    if remainder > len(eligible):
        raise ValueError('Cannot exhaust the requested token budget')
    if remainder:
        priority = sorted(eligible, key=lambda i: (hashlib.sha256(f'{SEED}|{ids[i]}'.encode()).digest(), ids[i]))
        allocated[priority[:remainder]] += 1
    return allocated


def at_budget(row, allowance, raw):
    if type(allowance) is not int or not 1 <= allowance <= row['generated_tokens']:
        raise ValueError('The budget must expose a nonempty prefix of the recorded token stream')
    if allowance == row['generated_tokens']:
        return row
    config = raw.record['generation_config']
    flags = emitted_tokens(row['generated_token_ids'][:allowance], eos_ids=config['eos_token_id'],
                          pad_id=config['pad_token_id'], capacity=allowance)
    if flags['stopped_on_eos']:
        raise ValueError('A truncated emitted sequence cannot contain a prior EOS')
    answer = raw.tokenizer.decode(flags['generated_token_ids'], skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)
    return {**row, **flags, 'answer_text': answer}


def read_arm(args, variant, path, digest):
    folder = owned(path)
    run_path = folder / 'run.json'
    if sha256(run_path) != digest:
        raise ValueError('Expected exact inference run bytes')
    record = json.loads(run_path.read_bytes())
    required(record, dict(status='completed', split='validation', task='given_route', seed=SEED,
                          variant=variant, test_dispatch_allowed=False))
    raw = PortablePredictions(SimpleNamespace(
        inference_run=folder, inference_sha256=digest, snapshot=args.snapshot,
        snapshot_sha256=args.snapshot_sha256, sft_verification=owned(record['verification']),
        sft_verification_sha256=record['terminal_verification_sha256']))
    rows = [row for part in raw.chunks() for row in part]
    if len(rows) != record['requested_unique_samples'] or raw.audit is None:
        raise ValueError('All requested predictions and their completed audit are required')
    return raw, rows


def visible_requests(raw, rows):
    table = raw.population.table.select(['input_ids', 'prefix_tokens'])
    return [(row['traj_id'], row['given_route'], item['input_ids'][:item['prefix_tokens']])
            for row, item in zip(rows, table.to_pylist(), strict=True)]


def decode_arm(raw, rows, allowances, out):
    model, source = native_assets(raw)
    road_path = source['data'] / 'rn/edge_info.csv'
    raw.evidence.check(road_path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(road_path)
    decoder = EmittedDecoder(model, roads, source['cfg']['mbr'], source['prepared']['normalization'],
                             city=raw.record['city'], variant=raw.record['variant'])
    out.mkdir()
    shards = []
    for i, start in enumerate(range(0, len(rows), 1024)):
        window = zip(rows[start:start+1024], allowances[start:start+1024].tolist(), strict=True)
        entries = [decode_row(at_budget(row, allowance, raw), decoder) for row, allowance in window]
        path = out / f'chunk_{i:06d}.parquet'
        write_prediction_shard(path, entries, DECODE_SCHEMA)
        shards.append(dict(path=str(path), sha256=sha256(path), rows=len(entries)))
    return source, roads, shards


def execute(args, out, record):
    arms = {variant: read_arm(args, variant, path, digest)
            for variant, path, digest in sorted(args.arm)}
    ref_raw, ref_rows = arms['E3-a']
    requests = visible_requests(ref_raw, ref_rows)
    ids = [row[0] for row in requests]
    for raw, rows in arms.values():
        required(raw.record, {key: ref_raw.record[key] for key in GENERATION_FIELDS})
        if visible_requests(raw, rows) != requests:
            raise ValueError('Exact same public prompts and route conditions required')

    lengths = {variant: [row['generated_tokens'] for row in rows]
               for variant, (_, rows) in arms.items()}
    total = min(sum(item) for item in lengths.values())
    record.update(city=ref_raw.record['city'], requested=len(ids), emitted_token_budget=total,
                  common_prefix_tokens=sum(len(item[2]) for item in requests), stage='decode')
    dump_json(out / 'run.json', record)

    decoded = {}
    for variant, (raw, rows) in arms.items():
        allowances = equal_share(lengths[variant], total, ids)
        source, roads, shards = decode_arm(raw, rows, allowances, out / variant)
        decoded[variant] = (source, roads, shards, allowances)
        print(f'{variant}: decoded {len(ids)} requests at {int(allowances.sum())} emitted tokens', flush=True)

    # The full reference trajectories enter only after all prediction bytes are sealed.
    record['stage'] = 'score'
    dump_json(out / 'run.json', record)
    references = reference_rows(decoded['E3-a'][0], 'validation')
    results = {}
    hashes = {}
    for variant, (raw, _) in arms.items():
        source, roads, shards, allowances = decoded[variant]
        decoded_rows = []
        for item in shards:
            raw.evidence.check(item['path'], item['sha256'])
            table = pq.read_table(item['path'])
            if table.schema != DECODE_SCHEMA or table.num_rows != item['rows']:
                raise ValueError('Unexpected sealed decoded schema or count')
            decoded_rows.extend(table.to_pylist())
        if [r['traj_id'] for r in decoded_rows] != ids or sum(r['generated_tokens'] for r in decoded_rows) != total:
            raise ValueError('Decoded rows differ from the common requests or emitted-token budget')
        metrics = score_generated_population(references, decoded_rows, roads, raw.record['city'])
        pin(raw.evidence, source['evidence'].hashes)
        raw.evidence.recheck()
        for path, digest in raw.evidence.hashes.items():
            if path in hashes and digest != hashes[path]:
                raise ValueError('Arms disagree on a shared artifact')
            hashes[path] = digest
        results[variant] = dict(metrics=metrics, original_emitted_tokens=sum(lengths[variant]),
                                retained_emitted_tokens=total,
                                budget_clipped_samples=int(np.count_nonzero(allowances < lengths[variant])),
                                minimum_allowance=int(allowances.min()), maximum_allowance=int(allowances.max()),
                                inference_run=str(raw.path), decoded_shards=shards)
        print(json.dumps(dict(arm=variant, coverage=metrics['valid_generation_coverage'],
                              clipped=results[variant]['budget_clipped_samples'])), flush=True)

    report = dict(arms=results, matched_emitted_tokens=True, common_prefix_tokens=record['common_prefix_tokens'],
                  emitted_token_budget=total, scope='Comparison of sealed stochastic token streams using only their prefixes.',
                  allocation='Each request gets one token per round until EOS or the common pool ends; last-round ties use SHA256 of seed42 and trip ID.',
                  accounting='Includes EOS, excludes padding; matches emitted and public prompt tokens. Training tokens and actual GPU time are not matched.',
                  formal_hypothesis_result=False)
    dump_json(out / 'metrics.json', report)
    record.update(stage='completed', source_sha256=hashes, metrics_sha256=sha256(out / 'metrics.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', action='append', required=True, nargs=3,
                   metavar=('VARIANT', 'INFERENCE_RUN', 'RUN_SHA256'))
    p.add_argument('--snapshot', required=True)
    p.add_argument('--snapshot-sha256', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    variants = [arm[0] for arm in args.arm]
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not 2 <= len(variants) == len(set(variants))
            or 'E3-a' not in variants or not set(variants).issubset(VARIANTS)):
        p.error('Use CPU and provide E3-a plus one or both unique comparison arms')
    torch.set_num_threads(1)
    out = owned(args.output)
    args.snapshot = owned(args.snapshot)
    git = revision()
    out.mkdir(parents=True, exist_ok=False)
    code = {path: sha256(ROOT / path) for path in sorted(set(code_paths(__file__)) | set(SOURCE_EXTRAS))}
    r = dict(kind='stage2_pilot10_emitted_token_budget', status='running', stage='authenticate',
             seed=SEED, split='validation', test_dispatch_allowed=False, full_dispatch_allowed=False,
             data_fraction=0.1, formal_hypothesis_result=False, gpu_hours=0, git_revision=git,
             source_code_sha256=code, started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(out / 'run.json', r)
    try:
        execute(args, out, r)
        if any(sha256(ROOT / path) != digest for path, digest in code.items()):
            raise ValueError('Budget replay source changed')
        r['status'] = 'completed'
    except BaseException as error:
        r.update(status='failed', error=repr(error))
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(out / 'run.json', r)


if __name__ == '__main__':
    main()
