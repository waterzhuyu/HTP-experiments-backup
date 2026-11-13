"""CPU full VAL/TEST emitted GPS decoding. Every requested trip has an output row."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import CITY_COUNTS, Evidence, verified_rq_source
from .stage2_generation_decode import EmittedDecoder, InvalidGeneration, MAX_POINTS
from .stage2_inference_core import GENERATION_SCHEMA, emitted_tokens, write_prediction_shard
from .stage2_inference_run import SOURCES as INFERENCE_SOURCES, validate_inference_gate
from .stage2_model_source import load_terminal_tokenizer
from .stage2_task_corpus import original_route
from .stage2_task_source import TaskCorpus


SOURCES = list(dict.fromkeys([*INFERENCE_SOURCES,
    'src/htp_reproduction/stage2_model_source.py', 'src/htp_reproduction/h1_view_sources.py',
    'src/htp_reproduction/stage2_generation_decode.py', 'src/htp_reproduction/stage2_generation_decode_run.py',
    'src/htp_reproduction/stage2_decode.py', 'src/htp_reproduction/stage2_rqvae.py',
    'src/htp_reproduction/stage2_encoder.py', 'src/htp_reproduction/decode.py',
    'third_party/htp/stage3_traj_generation.py', 'third_party/htp/model/rqvae.py']))
DECODE_SCHEMA = pa.schema([
    ('traj_id', pa.int64()), ('status', pa.string()), ('failure_reason', pa.string()),
    ('stopped_on_eos', pa.bool_()), ('hit_generation_cap', pa.bool_()),
    ('generated_tokens', pa.int32()), ('gps_traj', pa.list_(pa.list_(pa.float64(), 2))),
    ('road_traj', pa.list_(pa.int32())), ('timestamps_s', pa.list_(pa.float64())),
    ('duplicate_time_intervals', pa.int32()), ('segment_road_agreement', pa.float64()),
    ('decode_seconds', pa.float64()),
])


def validate_raw_row(row, tokenizer, manifest):
    """Reconstruct the saved answer from raw emitted IDs, not a stored target."""
    config = manifest['generation_config']
    tokens = row['generated_token_ids']
    if any(v >= len(tokenizer) for v in tokens):
        raise ValueError('Generated token ID outside shared vocabulary')
    flags = emitted_tokens(tokens, eos_ids=config['eos_token_id'], pad_id=config['pad_token_id'],
        capacity=manifest['max_new_tokens'])
    if any(row[k] != v for k, v in flags.items()):
        raise ValueError('Raw emitted tokens and stop flags differ')
    text = tokenizer.decode(tokens[:-1] if flags['stopped_on_eos'] else tokens,
        skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if text != row['answer_text']:
        raise ValueError('Saved answer differs from actual emitted token IDs')


def decode_row(row, decoder):
    start = time.monotonic()
    result = {k: row[k] for k in ['traj_id', 'stopped_on_eos', 'hit_generation_cap', 'generated_tokens']}
    emitted = {k: row[k] for k in ['traj_id', 'answer_text', 'given_route', 'stopped_on_eos', 'hit_generation_cap']}
    try:
        gps = decoder.decode(emitted)
    except InvalidGeneration as error:
        result.update(status='invalid_generation', failure_reason=str(error), gps_traj=None,
            road_traj=None, timestamps_s=None, duplicate_time_intervals=None, segment_road_agreement=None)
    else:
        result.update(status='decoded', failure_reason=None,
            gps_traj=np.asarray(gps['gps_traj']).tolist(), road_traj=np.asarray(gps['road_traj']).tolist(),
            timestamps_s=np.asarray(gps['timestamps_s']).tolist(),
            duplicate_time_intervals=int(gps['duplicate_time_intervals']),
            segment_road_agreement=gps['segment_road_agreement'])
    result['decode_seconds'] = time.monotonic() - start
    return result


def authenticated_predictions(path, evidence):
    manifest = evidence.record(path / 'run.json')
    city, split = manifest.get('city'), manifest.get('split')
    if city not in CITY_COUNTS or split not in ['validation', 'test']:
        raise ValueError('Known full VAL/TEST city required')
    count = CITY_COUNTS[city][split]
    expected = dict(kind='stage2_full_task_inference', status='completed', task='given_route', seed=42,
        completed_samples=count, requested_unique_samples=count, full_unique_coverage=True)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Completed full new given-route inference required')
    for name, digest in manifest['source_code_sha256'].items():
        evidence.check(ROOT / name, digest)
    for name, digest in manifest['source_sha256'].items():
        evidence.check(name, digest)
    sft_path = Path(manifest['sft_run'])
    evidence.check(sft_path / 'run.json', manifest['source_sft_run_sha256'])
    sft = evidence.record(sft_path / 'run.json')
    evidence.check(manifest['verification'], manifest['terminal_verification_sha256'])
    verification = evidence.record(manifest['verification'])
    validate_inference_gate(verification, sft, sft_path, manifest['source_sft_run_sha256'])
    if any(sft.get(k) != manifest[k] for k in ['city', 'variant', 'task']):
        raise ValueError('Inference model identity differs')
    actual = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p.name != 'run.json'}
    if actual != set(manifest['output_sha256']):
        raise ValueError('Missing/unrecorded raw inference output')
    for name, digest in manifest['output_sha256'].items():
        if not (path / name).resolve().is_relative_to(path):
            raise ValueError('Raw output outside inference artifact')
        evidence.check(path / name, digest)
    if len(manifest['shards']) != math.ceil(count / 1024):
        raise ValueError('Incomplete raw prediction shard schedule')
    return manifest


def decoder_assets(manifest, evidence):
    city, variant = manifest['city'], manifest['variant']
    task_path = Path(manifest['source_corpus'])
    evidence.check(task_path / 'run.json', manifest['source_task_run_sha256'])
    task_record = evidence.record(task_path / 'run.json')
    # TaskCorpus must compare the original data provenance before decoder-only
    # model/checkpoint evidence is added. Otherwise E3-a rejects valid corpora.
    source = verified_rq_source(task_record['source_corpus'])
    corpus = TaskCorpus(task_path, source, variant=variant, task='given_route')
    if source['city'] != city or corpus.record != task_record:
        raise ValueError('Task source changed or differs from inference city')
    evidence.hashes.update(source['evidence'].hashes)
    tokenizer_path = None
    encoded = None
    if variant != 'E3-a':
        encoded = evidence.record(Path(task_record['encoded_artifact']) / 'run.json')
        if (encoded.get('status') != 'completed' or encoded.get('variant') != variant
                or encoded.get('city') != city or encoded.get('view') != 'full_native'):
            raise ValueError('Correct full native encoded tokenizer source required')
        tokenizer_path = encoded['model_provenance']['training_run']
    model, model_source, provenance = load_terminal_tokenizer(task_record['source_corpus'],
        variant=variant, tokenizer_path=tokenizer_path)
    if model_source['city'] != city or (encoded and encoded['model_provenance'] != provenance):
        raise ValueError('GPS decoder differs from SFT answer tokenizer')
    for name, digest in model_source['evidence'].hashes.items():
        if name in evidence.hashes and evidence.hashes[name] != digest:
            raise ValueError('Decoder and task source fingerprints differ')
        evidence.hashes[name] = digest
    return model, source, corpus, provenance


def execute(args, report):
    evidence = Evidence()
    manifest = authenticated_predictions(args.inference_run, evidence)
    city, variant, split = manifest['city'], manifest['variant'], manifest['split']
    model, source, corpus, provenance = decoder_assets(manifest, evidence)
    task_path, task_record = corpus.path, corpus.record
    # Read public condition/boundary columns only; no reference GPS/count/duration/answer.
    conditions = {}
    for shard in corpus.record['splits'][split]['shards']:
        table = pq.read_table(shard['path'], columns=['traj_id', 'prompt', 'prefix_tokens', 'match_status'])
        for row in table.to_pylist():
            trip = row['traj_id']
            if trip in conditions:
                raise ValueError('Duplicate public condition')
            conditions[trip] = dict(given_route=original_route(row['prompt'], source['cfg']['num_roads']),
                prefix_tokens=row['prefix_tokens'], match_status=row['match_status'])
    ids = source['ids'][split]
    if not np.array_equal(sorted(conditions), ids):
        raise ValueError('Public conditions differ from complete frozen population')
    tokenizer = AutoTokenizer.from_pretrained(task_path / 'tokenizer', local_files_only=True, trust_remote_code=False)
    roads_path = source['data'] / 'rn/edge_info.csv'
    norm_path = source['data'] / 'z_score.json'
    evidence.check(roads_path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    evidence.check(norm_path, source['prepared']['output_sha256']['z_score.json'])
    roads = pd.read_csv(roads_path)
    decoder = EmittedDecoder(model, roads, source['cfg']['mbr'], json.loads(norm_path.read_text()), variant=variant, city=city)
    report.update(city=city, variant=variant, split=split, task='given_route',
        requested_unique_samples=len(ids), source_inference_id=manifest['experiment_id'],
        source_inference_git=manifest['git_revision'], source_inference_run_sha256=sha256(args.inference_run / 'run.json'),
        model_provenance=provenance, source_corpus=task_record['source_corpus'],
        decoder_batch_size=1, max_generated_points=MAX_POINTS, time_origin='relative zero, never reference start time',
        inference_seconds=manifest['inference_seconds'], actual_budget_matched=False, formal_hypothesis_result=False,
        source_sha256=evidence.hashes.copy(), shards=[], completed_samples=0)
    dump_json(args.output / 'run.json', report)
    folder = args.output / 'predictions'
    folder.mkdir(exist_ok=False)
    statuses, failures = Counter(), Counter()
    points = zero_time = 0
    decode_seconds = 0.
    for index, shard in enumerate(manifest['shards']):
        path = args.inference_run / 'predictions' / f'chunk_{index:06d}.parquet'
        size = min(1024, len(ids) - index * 1024)
        if Path(shard['path']).resolve() != path or shard['rows'] != size:
            raise ValueError('Raw prediction shard layout differs')
        evidence.check(path, shard['sha256'])
        table = pq.read_table(path)
        if not table.schema.equals(GENERATION_SCHEMA, check_metadata=False) or table.num_rows != size:
            raise ValueError('Raw prediction schema/population differs')
        rows = table.to_pylist()
        if not np.array_equal([r['traj_id'] for r in rows], ids[index * 1024:index * 1024 + size]):
            raise ValueError('Raw inference changed frozen identity/order')
        output = []
        for row in rows:
            if any(row[k] != v for k, v in conditions[row['traj_id']].items()):
                raise ValueError('Raw inference public condition differs')
            validate_raw_row(row, tokenizer, manifest)
            item = decode_row(row, decoder)
            output.append(item)
            statuses[item['status']] += 1
            decode_seconds += item['decode_seconds']
            if item['status'] == 'decoded':
                points += len(item['gps_traj'])
                zero_time += item['duplicate_time_intervals']
            else:
                failures[item['failure_reason']] += 1
        dest = folder / path.name
        write_prediction_shard(dest, output, DECODE_SCHEMA)
        report['shards'].append(dict(path=str(dest), rows=len(output), sha256=sha256(dest)))
        report.update(completed_samples=sum(statuses.values()), statuses=dict(statuses), failures=dict(failures))
        dump_json(args.output / 'run.json', report)
        print(json.dumps(dict(completed_samples=report['completed_samples'], statuses=dict(statuses))), flush=True)
    evidence.recheck()
    if sum(statuses.values()) != len(ids):
        raise ValueError('Incomplete decoded-row population')
    report.update(full_unique_coverage=True, decoded_samples=statuses['decoded'],
        valid_generation_coverage=statuses['decoded'] / len(ids), generated_points=points,
        duplicate_time_intervals=zero_time, decode_seconds=decode_seconds,
        source_sha256=evidence.hashes.copy(),
        output_sha256={str(p.relative_to(args.output)):sha256(p) for p in args.output.rglob('*') if p.is_file() and p.name != 'run.json'},
        limitation='All frozen requested IDs retained, malformed outputs have null GPS. Strict grammar and per-trip batch1 are new common controls; not an unchanged upstream reproduction. CPU decode only; no quality metrics/H2 decision yet. Relative generated timing never uses truth.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inference-run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    git = revision()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU GPS decode must expose no GPU')
    torch.set_num_threads(1)
    args.inference_run = args.inference_run.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(experiment_id=args.output.name, kind='stage2_full_generated_gps_decode', status='running',
        seed=42, device='cpu', cpu_threads=1, gpu_hours=0, git_revision=git, inference_run=str(args.inference_run),
        started_utc=datetime.now(timezone.utc).isoformat(), source_code_sha256={n:sha256(ROOT / n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_generation_decode_run', *sys.argv[1:]])
    dump_json(args.output / 'run.json', report)
    try:
        execute(args, report)
        for name, digest in report['source_code_sha256'].items():
            if sha256(ROOT / name) != digest:
                raise ValueError('Decoder implementation changed')
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='failed', exception=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-start, finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(args.output / 'run.json', report)


if __name__ == '__main__':
    main()
