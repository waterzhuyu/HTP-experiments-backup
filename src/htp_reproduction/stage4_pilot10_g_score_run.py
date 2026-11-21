"""Decode and score both H4 generation tasks on their requested frozen VAL population."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .common import ROOT, dump_json, revision, sha256
from .stage2_generation_decode import EmittedDecoder, InvalidGeneration
from .stage2_generation_decode_run import DECODE_SCHEMA, decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import write_prediction_shard
from .stage2_pilot10_decoded_source import validate_decoded_support
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_pilot10_task_corpus import pin
from .stage2_task_corpus import original_route
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_joint_preflight import load_stage4_producer
from .stage4_pilot10_od_conditions import OD_FIELDS
from .stage4_pilot10_od_contract import emitted_input
from .stage4_pilot10_od_corpus import artifact_for, load_conditions
from .stage4_pilot10_od_evaluate import PREDICTION_FIELDS, decode_od, score_od
from .stage4_pilot10_val_predictions import ValidationPredictions


GIVEN_ROUTE = 'given_route'
OD = 'origin_destination'
OD_SCHEMA = DECODE_SCHEMA.append(pa.field('emitted_route', pa.list_(pa.int32())))
CHUNK_ROWS = 256


def generation_sources(packet):
    e = packet.evidence
    city, variant = packet.record['city'], packet.record['variant']
    slug = variant.lower().replace('-', '')
    folder = artifact_for('stage2_tasks', f'stage2_{city}_{slug}_pilot10_given_route_corpus_seed42_attempt1')
    check = artifact_for('checks', f'stage2_{city}_{slug}_pilot10_given_route_corpus_terminal_seed42_attempt1.json')
    e.check(check, packet.record['source_sha256'][str(check)])
    receipt = e.record(check)
    if any(receipt.get(k) != v for k, v in dict(kind='stage2_pilot10_task_terminal_verification',
            status='passed', city=city, variant=variant, task=GIVEN_ROUTE, seed=42, corpus=str(folder),
            test_dispatch_allowed=False).items()):
        raise ValueError('Own certified given-route corpus required')
    e.check(folder / 'run.json', receipt['source_run_sha256'])
    given = e.record(folder / 'run.json')
    od_path = artifact_for('checks', f'stage4_{city}_{slug}_pilot10_od_corpus_seed42_20261122_attempt1_verified.json')
    od, _ = load_stage4_producer(od_path, packet.record['source_sha256'][str(od_path)],
        'stage4_pilot10_od_corpus_verification', city, variant, e)
    model, source, provenance = load_terminal_pilot10(
        given['tokenizer_run'], city=city, variant=variant, manifest_path=given['population_manifest'])
    if (given['model_provenance'] != provenance or od['population_manifest'] != given['population_manifest']
            or source['normalization_fit_scope'] != 'selected TRAIN only'
            or source['prepared']['normalization'] != source['population']['normalization']
            or not np.array_equal(source['ids']['validation'], packet.ids)
            or model.training or any(p.requires_grad or p.device.type != 'cpu' for p in model.parameters())):
        raise ValueError('Own frozen CPU decoder and exact selected TRAIN normalization required')
    pin(e, source['evidence'].hashes)
    road_path = source['data'] / 'rn/edge_info.csv'
    e.check(road_path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(road_path)
    count = packet.record['num_roads']
    if len(roads) != count or count != source['cfg']['num_roads']:
        raise ValueError('Static roads and decoder vocabulary differ')
    decoder = EmittedDecoder(model, roads, source['cfg']['mbr'], source['prepared']['normalization'],
                             variant=variant, city=city)
    condition_rows = []
    scope = given['splits']['validation']
    if scope['status'] != 'completed' or scope['samples'] != len(packet.ids):
        raise ValueError('Missing given-route observed evaluation conditions')
    for shard in scope['shards']:
        path = owned(shard['path'])
        if receipt['verified_artifact_sha256'].get(str(path)) != shard['sha256']:
            raise ValueError('Given-route prompt was not audited')
        e.check(path, shard['sha256'])
        table = pq.read_table(path, columns=['traj_id', 'prompt', 'match_status', 'prefix_tokens'])
        if table.num_rows != shard['rows']:
            raise ValueError('Given-route prompt shard count differs')
        condition_rows.extend(table.to_pylist())
    if [r['traj_id'] for r in condition_rows] != packet.ids.tolist():
        raise ValueError('Given route public conditions and frozen inference IDs differ')
    return decoder, roads, source, od, condition_rows, provenance


def score_inputs(packet, source, od):
    e = packet.evidence
    city = packet.record['city']
    all_conditions, n = load_conditions(od['conditions'], od['population_manifest'], city, od['conditions_sha256'], e)
    conditions = dict(zip(OD_FIELDS, all_conditions['validation'], strict=True))
    if n != packet.record['num_roads'] or not np.array_equal(conditions['traj_ids'], packet.ids):
        raise ValueError('Frozen public endpoint condition count or identity differs')
    graph = source['data'] / 'rn/edge_graph.csv'
    e.check(graph, source['prepared']['source_sha256']['rn/edge_graph.csv'])
    edges = pd.read_csv(graph, usecols=['from_edge_id', 'to_edge_id'])[['from_edge_id', 'to_edge_id']].to_numpy()
    if edges.dtype.kind not in 'iu' or np.any(edges < 0) or np.any(edges >= n):
        raise ValueError('Directed graph contains roads outside the fixed vocabulary')
    adjacent = [set() for _ in range(n)]
    for start, end in edges:
        adjacent[start].add(end)
    references = reference_rows(source, 'validation')
    pin(e, source['evidence'].hashes)
    return references, conditions, adjacent


def decode_given_path(predictions, context, decoder, *, city, variant, num_roads):
    output = []
    for prediction, public in zip(predictions, context, strict=True):
        if any(prediction[k] != public[k] for k in ('traj_id', 'match_status', 'prefix_tokens')):
            raise ValueError('Given-route decoder must receive the observed public route for that trip')
        raw = {k: prediction[k] for k in PREDICTION_FIELDS}
        raw['given_route'] = original_route(public['prompt'], num_roads)
        decoded = decode_row(raw, decoder)
        validate_decoded_support(decoded, raw, num_roads=num_roads, city=city, variant=variant)
        output.append(decoded)
    return output


def decode_od_path(predictions, decoder, *, city, variant, num_roads):
    raw = [{k: prediction[k] for k in PREDICTION_FIELDS} for prediction in predictions]
    output = []
    for prediction in raw:
        decoded = decode_od(prediction, decoder, city=city, variant=variant, num_roads=num_roads)
        try:
            supported = emitted_input({k: v for k, v in prediction.items() if k != 'generated_tokens'},
                                      city=city, variant=variant, num_roads=num_roads)
        except InvalidGeneration as error:
            if (decoded['status'] != 'invalid_generation' or decoded['failure_reason'] != str(error)
                    or decoded['emitted_route'] is not None or decoded['gps_traj'] is not None):
                raise ValueError('Invalid OD generation must remain invalid') from error
        else:
            if decoded['emitted_route'] != supported['given_route']:
                raise ValueError('OD GPS decode must use its emitted route')
            validate_decoded_support(decoded, dict(supported, generated_tokens=prediction['generated_tokens']),
                                     num_roads=num_roads, city=city, variant=variant)
        output.append(decoded)
    return raw, output


def write_decoded(output, task, rows):
    folder = output / task
    folder.mkdir()
    schema = DECODE_SCHEMA if task == GIVEN_ROUTE else OD_SCHEMA
    shards = []
    for offset in range(0, len(rows), CHUNK_ROWS):
        path = folder / f'chunk_{len(shards):06d}.parquet'
        chunk = rows[offset:offset + CHUNK_ROWS]
        write_prediction_shard(path, chunk, schema)
        shards.append(dict(path=str(path), rows=len(chunk), sha256=sha256(path)))
    return dict(rows=len(rows), statuses=dict(Counter(r['status'] for r in rows)),
                decode_seconds=sum(r['decode_seconds'] for r in rows), shards=shards)


def execute(a, output, record):
    predictions = ValidationPredictions(a.inference, a.inference_sha256)
    data = predictions.record
    packet = predictions.packet
    city, variant = data['city'], data['variant']
    g = predictions.rows(GIVEN_ROUTE)
    od = predictions.rows(OD)
    decoder, roads, source, conditions, public_route, provenance = generation_sources(packet)
    options = dict(city=city, variant=variant, num_roads=packet.record['num_roads'])
    d_given = decode_given_path(g, public_route, decoder, **options)
    r_od, d_od = decode_od_path(od, decoder, **options)
    decoded = {GIVEN_ROUTE: write_decoded(output, GIVEN_ROUTE, d_given), OD: write_decoded(output, OD, d_od)}
    # True GPS, paths and timestamps enter the metric code only after both decoding passes.
    refs, public_endpoints, graph = score_inputs(packet, source, conditions)
    scores = {GIVEN_ROUTE: score_generated_population(refs, d_given, roads, city),
              OD: score_od(refs, d_od, r_od, public_endpoints, graph, roads, city=city, variant=variant)}
    for task, result in scores.items():
        task_metric = result if task == GIVEN_ROUTE else result['gps_quality']
        if task_metric['requested_samples'] != len(packet.ids) or task_metric['statuses'] != decoded[task]['statuses']:
            raise ValueError('Scorer did not retain all requested generations and their decode status')
    predictions.evidence.recheck()
    return dict(city=city, variant=variant, arm=data['arm'], decoder_provenance=provenance,
                decoded=decoded, metrics=scores, source_sha256=predictions.evidence.hashes,
                inference_cost={t: {k: data['tasks'][t][k] for k in ('input_tokens', 'output_tokens',
                                'reserved_output_tokens', 'inference_seconds', 'capped_samples')} for t in scores},
                output_sha256={str(p.relative_to(output)): sha256(p) for p in output.rglob('*.parquet')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference', required=True, type=Path)
    p.add_argument('--inference-sha256', required=True)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Frozen decoder and GPS scoring are CPU only')
    torch.set_num_threads(1)
    output = owned(a.output)
    output.mkdir(parents=True, exist_ok=False)
    hashes = {n: sha256(ROOT / n) for n in code_paths(__file__)}
    record = dict(kind='stage4_pilot10_g_evaluation', status='running', seed=42, gpu_hours=0,
                  split='validation', test_dispatch_allowed=False, git_revision=revision(), source_code_sha256=hashes,
                  inference=str(owned(a.inference)), inference_sha256=a.inference_sha256,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(output / 'run.json', record)
    try:
        result = execute(a, output, record)
        if any(sha256(ROOT / n) != digest for n, digest in hashes.items()):
            raise ValueError('GPS scoring code changed')
        record.update(status='completed', **result)
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output / 'run.json', record)


if __name__ == '__main__':
    main()
