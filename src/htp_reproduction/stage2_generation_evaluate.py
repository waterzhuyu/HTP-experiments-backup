"""Score complete new decoded VAL/TEST generations on CPU, without filtering IDs."""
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
import pandas as pd
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import CITY_COUNTS, Evidence, verified_rq_source
from .stage2_generation_decode import InvalidGeneration, MAX_POINTS, emitted_support
from .stage2_generation_decode_run import DECODE_SCHEMA, SOURCES as DECODE_SOURCES, authenticated_predictions
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import GENERATION_SCHEMA


SOURCES = list(dict.fromkeys([*DECODE_SOURCES, 'src/htp_reproduction/official_metrics.py',
    'src/htp_reproduction/stage2_generation_metrics.py', 'src/htp_reproduction/stage2_generation_evaluate.py',
    'third_party/htp/stage4_evaluation.py']))


def reference_rows(source, split):
    """Read reference geometry only after inference/decode completion is verified."""
    selected = np.zeros(len(source['raw']), dtype=bool)
    selected[source['indices'][split]] = True
    raw_ids = source['raw'].traj_id.to_numpy()
    offset = 0
    result = []
    for batch in pq.ParquetFile(source['raw_path']).iter_batches(batch_size=4096,
            columns=['traj_id', 'geometry', 'opath', 'time']):
        end = offset + batch.num_rows
        if end > len(raw_ids) or not np.array_equal(batch.column('traj_id').to_numpy(), raw_ids[offset:end]):
            raise ValueError('Reference raw trip identity/order differs')
        positions = np.flatnonzero(selected[offset:end])
        if len(positions):
            for row in batch.take(positions).to_pylist():
                result.append(dict(traj_id=row['traj_id'], gps_traj=np.asarray(row['geometry']),
                    road_traj=np.asarray(row['opath']), timestamps_s=np.asarray(row['time'])))
        offset = end
    result.sort(key=lambda r: r['traj_id'])
    if offset != len(raw_ids) or not np.array_equal([r['traj_id'] for r in result], source['ids'][split]):
        raise ValueError('Reference must cover the complete frozen split exactly once')
    return result


def validate_decoded_support(row, raw, *, variant, num_roads, city):
    """Check lengths/times against emitted symbols, never reference support."""
    for name in ['traj_id', 'stopped_on_eos', 'hit_generation_cap', 'generated_tokens']:
        if row[name] != raw[name]:
            raise ValueError('Decoded row differs from its raw generation identity/termination')
    emitted = {k: raw[k] for k in ['traj_id', 'answer_text', 'given_route', 'stopped_on_eos', 'hit_generation_cap']}
    try:
        support = emitted_support(emitted, variant=variant, num_roads=num_roads,
            cadence_seconds=10. if city == 'chengdu' else 15.)
    except InvalidGeneration as error:
        if row['status'] != 'invalid_generation' or row['failure_reason'] != str(error):
            raise ValueError('Malformed emitted answer was repaired or misclassified') from error
        return
    if row['status'] == 'invalid_generation':
        if row['failure_reason'] not in ['nonfinite_token_conditioned_decoder', 'invalid_decoded_geographic_coordinate']:
            raise ValueError('Unexplained failure of syntactically valid generated tokens')
        return
    if (row['status'] != 'decoded' or len(row['gps_traj']) != support['generated_point_count']
            or not np.array_equal(row['timestamps_s'], support['timestamps_s'])
            or row['duplicate_time_intervals'] != support['duplicate_time_intervals']
            or (variant == 'E3-a') != (row['segment_road_agreement'] is None)):
        raise ValueError('Decoded point/time support differs from emitted symbols')


def authenticated_decode(path, evidence):
    record = evidence.record(path / 'run.json')
    city, split = record.get('city'), record.get('split')
    if city not in CITY_COUNTS or split not in ['validation', 'test']:
        raise ValueError('Known full frozen VAL/TEST city required')
    count = CITY_COUNTS[city][split]
    expected = dict(kind='stage2_full_generated_gps_decode', status='completed', seed=42, task='given_route',
        requested_unique_samples=count, completed_samples=count, full_unique_coverage=True,
        decoder_batch_size=1, max_generated_points=MAX_POINTS)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Complete new emitted-GPS decode of every frozen trip required')
    for name, digest in record['source_code_sha256'].items():
        evidence.check(ROOT / name, digest)
    for name, digest in record['source_sha256'].items():
        evidence.check(name, digest)
    files = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file() and p.name != 'run.json'}
    if files != set(record['output_sha256']):
        raise ValueError('Missing/unrecorded decoded output')
    for name, digest in record['output_sha256'].items():
        if not (path / name).resolve().is_relative_to(path):
            raise ValueError('Output outside decoded artifact')
        evidence.check(path / name, digest)
    if len(record['shards']) != math.ceil(count / 1024):
        raise ValueError('Incomplete decoded shard schedule')
    inference_path = Path(record['inference_run']).resolve()
    evidence.check(inference_path / 'run.json', record['source_inference_run_sha256'])
    raw = authenticated_predictions(inference_path, evidence)
    if (any(raw[k] != record[k] for k in ['city', 'variant', 'split', 'task', 'requested_unique_samples'])
            or raw['experiment_id'] != record['source_inference_id'] or raw['git_revision'] != record['source_inference_git']):
        raise ValueError('Decoded source differs from full raw inference')
    return record, raw, inference_path


def execute(args, report):
    evidence = Evidence()
    decoded, raw, inference_path = authenticated_decode(args.decode_run, evidence)
    city, split, variant = decoded['city'], decoded['split'], decoded['variant']
    source = verified_rq_source(decoded['source_corpus'])
    if source['city'] != city:
        raise ValueError('Reference city differs')
    for name, digest in source['evidence'].hashes.items():
        if evidence.hashes.get(name) != digest:
            raise ValueError('Reference data differs from authenticated generation source')
    roads_path = source['data'] / 'rn/edge_info.csv'
    evidence.check(roads_path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(roads_path)
    references = reference_rows(source, split)
    ids = source['ids'][split]
    report.update(city=city, split=split, variant=variant, task='given_route', requested_samples=len(ids),
        source_decode_id=decoded['experiment_id'], source_decode_git=decoded['git_revision'],
        source_decode_run_sha256=sha256(args.decode_run / 'run.json'), source_inference_id=raw['experiment_id'],
        source_inference_git=raw['git_revision'], source_sha256=evidence.hashes.copy(),
        formal_hypothesis_result=False, actual_budget_matched=False,
        reference_access='Reference GPS/opath/time read only after exact completed new inference and GPS decode authentication')
    dump_json(args.output / 'run.json', report)
    def predictions():
        for index, shard in enumerate(decoded['shards']):
            path = args.decode_run / 'predictions' / f'chunk_{index:06d}.parquet'
            source_path = inference_path / 'predictions' / path.name
            size = min(1024, len(ids) - index*1024)
            raw_shard = raw['shards'][index]
            if (Path(shard['path']).resolve() != path or shard['rows'] != size
                    or Path(raw_shard['path']).resolve() != source_path or raw_shard['rows'] != size):
                raise ValueError('Complete decoded/raw shard layout differs')
            evidence.check(path, shard['sha256'])
            evidence.check(source_path, raw_shard['sha256'])
            table, raw_table = pq.read_table(path), pq.read_table(source_path)
            if (not table.schema.equals(DECODE_SCHEMA, check_metadata=False) or table.num_rows != size
                    or not raw_table.schema.equals(GENERATION_SCHEMA, check_metadata=False) or raw_table.num_rows != size):
                raise ValueError('Decoded/raw schema or population differs')
            if (not np.array_equal(table['traj_id'].to_numpy(), ids[index*1024:index*1024+size])
                    or not np.array_equal(raw_table['traj_id'].to_numpy(), table['traj_id'].to_numpy())):
                raise ValueError('Frozen raw/decoded identity/order differs')
            for row, original in zip(table.to_pylist(), raw_table.to_pylist(), strict=True):
                validate_decoded_support(row, original, variant=variant, num_roads=len(roads), city=city)
                yield row
            print(json.dumps(dict(authenticated_rows=index*1024+size)), flush=True)
    metrics = score_generated_population(references, predictions(), roads, city)
    for key in ['decoded_samples', 'valid_generation_coverage', 'statuses']:
        if metrics[key] != decoded[key]:
            raise ValueError('Measured decoded population differs from terminal manifest: ' + key)
    if (metrics['failure_reasons'] != decoded['failures']
            or metrics['spatial']['additional']['generated_points'] != decoded['generated_points']
            or metrics['physical']['generated']['zero_time_intervals'] != decoded['duplicate_time_intervals']
            or not np.isclose(metrics['decode_seconds'], decoded['decode_seconds'], rtol=1e-12, atol=1e-6)
            or not np.isclose(metrics['mean_generated_tokens'], raw['mean_generated_tokens'], rtol=1e-12, atol=1e-12)):
        raise ValueError('Measured failure/time/token summaries differ from immutable source')
    evidence.recheck()
    dump_json(args.output / 'metrics.json', metrics)
    report.update(metrics=metrics, full_unique_coverage=True, source_sha256=evidence.hashes.copy(),
        inference_seconds=raw['inference_seconds'], mean_inference_seconds_per_trip=raw['mean_inference_seconds_per_trip'],
        source_decode_seconds=decoded['decode_seconds'], metrics_sha256=sha256(args.output / 'metrics.json'),
        limitation='Single full model population only; no paired H2 decision or matched actual inference budget. Spatial HTP8 uses all references vs available generated geometry and cannot hide failed coverage; extended physical metrics retain all failures/invalid-time/no-interval outcomes. Reference matching and original split limitations remain.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--decode-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    git = revision()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Generation scoring must expose no GPU')
    torch.set_num_threads(1)
    args.decode_run = args.decode_run.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(experiment_id=args.output.name, kind='stage2_full_generation_evaluation', status='running',
        git_revision=git, seed=42, device='cpu', cpu_threads=1, gpu_hours=0, decode_run=str(args.decode_run),
        started_utc=datetime.now(timezone.utc).isoformat(), source_code_sha256={n:sha256(ROOT / n) for n in SOURCES},
        command=['uv','run','--frozen','python','-m','htp_reproduction.stage2_generation_evaluate', *sys.argv[1:]])
    dump_json(args.output / 'run.json', report)
    try:
        execute(args, report)
        for name, digest in report['source_code_sha256'].items():
            if sha256(ROOT / name) != digest:
                raise ValueError('Evaluation implementation changed')
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='failed', exception=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-start, finished_utc=datetime.now(timezone.utc).isoformat())
        dump_json(args.output / 'run.json', report)


if __name__ == '__main__':
    main()
