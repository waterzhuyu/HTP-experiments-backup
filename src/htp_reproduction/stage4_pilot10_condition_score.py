"""Score both condition arms against the same original frozen validation trips."""

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import emitted_tokens
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage4_pilot10_condition_infer as infer
from .stage4_pilot10_g_score_run import (GIVEN_ROUTE, decode_given_path, decode_od_path, generation_sources,
                                       score_inputs, write_decoded)
from .stage4_pilot10_h4_compare import generation_vector
from .stage4_pilot10_od_corpus import artifact_for
from .stage4_pilot10_od_evaluate import endpoint_errors, score_od
from .stage4_pilot10_val_preflight import GENERATE

KIND = 'stage4_pilot10_condition_shuffle_score'
PROMPT_FIELDS = ('traj_id', 'prefix_tokens', 'match_status', 'prompt_sha256')


def prediction_rows(root, run, arm, requests, tokenizer, evidence):
    folder = root / arm
    spec = run['arms'][arm]
    reserve, config = run['fixed_reservation'], run['generation_config']
    n = len(requests)
    names = [f'chunk_{i:06d}.parquet' for i in range(math.ceil(n / infer.CHUNK))]
    if (spec['rows'] != n or sorted(p.name for p in folder.iterdir()) != names
            or [item['file'] for item in spec['shards']] != names):
        raise ValueError('Condition predictions must cover every request with owned shards')
    rows = []
    for name, meta in zip(names, spec['shards'], strict=True):
        file = owned(folder / name)
        if file != folder / name:
            raise ValueError('Prediction shard must remain inside the submitted run')
        evidence.check(file, meta['sha256'])
        table = pq.read_table(file)
        if (table.schema != infer.DECODER_SCHEMA or table.num_rows != meta['rows']
                or table.num_rows != min(infer.CHUNK, n - len(rows))):
            raise ValueError('Prediction schema or shard length differs')
        rows.extend(table.to_pylist())
    for row, prompt in zip(rows, requests, strict=True):
        if any(row[k] != prompt[k] for k in PROMPT_FIELDS):
            raise ValueError('Prediction is paired with the wrong condition or recipient')
        atoms = row['generated_token_ids']
        checked = emitted_tokens(atoms, eos_ids=config['eos_token_id'], pad_id=config['pad_token_id'], capacity=reserve)
        answer = tokenizer.decode(atoms[:-1] if checked['stopped_on_eos'] else atoms,
                                  skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if any(row[k] != v for k, v in checked.items()) or row['answer_text'] != answer:
            raise ValueError('Emitted IDs, EOS or answer text differ')
    return rows


def supplied_routes(public_routes, permutation):
    return [dict(public_routes[donor], traj_id=recipient['traj_id'])
            for recipient, donor in zip(public_routes, permutation, strict=True)]


def compare(task, scores):
    left, right = (generation_vector({task: scores[arm]}, task) for arm in infer.ARMS)
    for arm, values in zip(infer.ARMS, (left, right), strict=True):
        for destination in ('origin', 'destination'):
            result = scores[arm]['endpoint_gps_errors'][destination]
            values[destination + '_gps_mean_error_m'] = (None if result is None else result['mean_m'], False)
    out = {}
    for k, (original, higher_is_better) in left.items():
        shuffled, direction = right[k]
        if direction != higher_is_better:
            raise ValueError('Metrics must agree on direction')
        delta = None if original is None or shuffled is None else (
            original - shuffled if higher_is_better else shuffled - original)
        out[k] = dict(original=original, shuffled=shuffled, degradation=delta,
                     relative_degradation=None if delta is None or not original else delta / abs(original),
                     higher_is_better=higher_is_better)
    return out


def execute(a, record):
    e = Evidence()
    path = a.inference / 'run.json'
    e.check(path, a.inference_sha256)
    run = e.record(path)
    if (run.get('kind') != infer.KIND or run.get('status') != 'completed' or run.get('split') != 'validation'
            or run.get('seed') != 42 or run.get('test_dispatch_allowed') is not False or run.get('gpu_hours', 0) <= 0
            or run.get('task') not in GENERATE or set(run['arms']) != set(infer.ARMS)
            or run.get('sampling') != infer.SAMPLING):
        raise ValueError('Exact paired GPU completion and sampler required')
    verify_code(run, e, paths=code_paths(infer.__file__))
    terminal = owned(run['sft_terminal'])
    e.check(terminal, run['sft_terminal_sha256'])
    certificate = e.record(terminal)
    if certificate.get('status') != 'passed' or certificate.get('arm') != run['sft_arm']:
        raise ValueError('Frozen adapter must be independently audited')
    opts = SimpleNamespace(plan=owned(run['plan']), plan_sha256=run['plan_sha256'],
                           variant=run['variant'], task=run['task'])
    packet, reserve, requests, permutation, budgets = infer.inputs(opts)
    city, variant, task = run['city'], run['variant'], run['task']
    n = len(packet.ids)
    if (city != packet.record['city'] or packet.digest != run['val_packet_sha256']
            or reserve != run['fixed_reservation'] or reserve != run['generation_config']['max_new_tokens']
            or n != run['requested_per_arm']):
        raise ValueError('Paired evaluation budget differs from the frozen plan')
    for arm in infer.ARMS:
        if any(run['arms'][arm][k] != budgets[arm][k] for k in ('rows', 'prefix_tokens', 'padded_input_slots')):
            raise ValueError('Saved condition arm budgets differ from the frozen preflight')
    slug = variant.lower().replace('-', '')
    folder = artifact_for('stage2_tasks', f'stage2_{city}_{slug}_pilot10_given_route_corpus_seed42_attempt1')
    for name, digest in packet.record['tokenizer_files'].items():
        e.check(folder / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(folder / 'tokenizer', local_files_only=True, trust_remote_code=False)
    if len(tokenizer) != packet.record['vocabulary_size'] or tokenizer.pad_token_id != packet.record['pad_token_id']:
        raise ValueError('Output decoding requires the exact validation tokenizer')
    rows = {arm: prediction_rows(a.inference, run, arm, requests[arm], tokenizer, e) for arm in infer.ARMS}
    decoder, roads, source, conditions, public_routes, provenance = generation_sources(packet)
    options = dict(city=city, variant=variant, num_roads=len(roads))
    if task == GIVEN_ROUTE:
        contexts = dict(original=public_routes, shuffled=supplied_routes(public_routes, permutation))
        decoded = {arm: decode_given_path(rows[arm], contexts[arm], decoder, **options) for arm in infer.ARMS}
    else:
        od = {arm: decode_od_path(rows[arm], decoder, **options) for arm in infer.ARMS}
        decoded = {arm: od[arm][1] for arm in infer.ARMS}
    for arm in infer.ARMS:
        (a.output / arm).mkdir()
        write_decoded(a.output / arm, task, decoded[arm])

    # The original targets are opened only after both arms have decoded their emissions.
    refs, endpoints, graph = score_inputs(packet, source, conditions)
    if task == GIVEN_ROUTE:
        scores = {arm: dict(score_generated_population(refs, decoded[arm], roads, city),
                            endpoint_gps_errors=endpoint_errors(refs, decoded[arm])) for arm in infer.ARMS}
    else:
        scores = {arm: score_od(refs, decoded[arm], od[arm][0], endpoints, graph, roads, city=city, variant=variant)
                  for arm in infer.ARMS}
    pin(e, packet.evidence.hashes)
    e.recheck()
    record.update(city=city, variant=variant, task=task, sft_arm=run['sft_arm'], requested_per_arm=n,
                  metrics=scores, comparison=compare(task, scores), decoder_provenance=provenance,
                  source_sha256=e.hashes.copy(),
                  output_sha256={str(p.relative_to(a.output)): sha256(p) for p in a.output.rglob('*.parquet')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference', type=Path, required=True)
    parser.add_argument('--inference-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Condition score is CPU only')
    torch.set_num_threads(1)
    a.inference, a.output = owned(a.inference), owned(a.output)
    code = sorted(set(code_paths(__file__)) | {'third_party/htp/stage3_traj_generation.py',
                                              'third_party/htp/stage4_evaluation.py'})
    record = dict(kind=KIND, status='running', seed=42, split='validation', gpu_hours=0,
                  test_dispatch_allowed=False, git_revision=revision(), source_code_sha256={n: sha256(ROOT / n) for n in code},
                  inference=str(a.inference), inference_sha256=a.inference_sha256,
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat())
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', record)
    try:
        execute(a, record)
        if any(sha256(ROOT / name) != digest for name, digest in record['source_code_sha256'].items()):
            raise ValueError('Condition scoring code changed')
        record['status'] = 'completed'
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['ended_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output / 'run.json', record)


if __name__ == '__main__':
    main()
