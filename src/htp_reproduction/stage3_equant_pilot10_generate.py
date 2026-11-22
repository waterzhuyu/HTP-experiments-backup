"""Generate and score one independently verified E-quant Qwen adapter."""

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage2_generation_decode import EmittedDecoder
from .stage2_generation_decode_run import DECODE_SCHEMA, decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import BATCH_SIZE, GENERATION_SCHEMA, InferencePopulation, write_prediction_shard
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_inference_run import infer_population
from .stage2_pilot10_model_source import load_terminal_pilot10, owned
from .stage2_pilot10_portable_evaluate import _FrozenPredictionTokenizer, required, shard_names
from .stage2_pilot10_prediction_source import audit_batch_journal, validate_raw_row
from .stage2_pilot10_sft_source import pin_owned_files
from .stage2_pilot10_task_corpus import pin
from .stage2_sft_source import load_adapter_exact
from .stage3_e2_pilot10_route_sft import bind_base, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_equant_emitted import SingleCodeEmittedDecoder
from .stage3_equant_pilot10_eval import load_arm
from .stage3_equant_pilot10_sft import bound_corpus
from . import verify_stage3_equant_pilot10_sft as verify
from .verify_stage3_e2_pilot10_route_sft import load_final_adapter, restore_model


INFERENCE_KIND = 'stage3_equant_pilot10_given_route_inference'
EVALUATION_KIND = 'stage3_equant_pilot10_given_route_evaluation'
EXTRAS = ('third_party/htp/stage3_traj_generation.py', 'third_party/htp/stage4_evaluation.py')


def prepare_population(trained, evidence):
    folder = owned(trained['corpus'])
    own = bound_corpus(folder, trained['corpus_sha256'], evidence)
    control_path = trained['control_corpus']
    control = own if control_path is None else bound_corpus(owned(control_path), trained['control_corpus_sha256'], evidence)
    for split in ('train', 'validation'):
        if own['splits'][split]['public_prefix_sha256'] != control['splits'][split]['public_prefix_sha256']:
            raise ValueError('Given-route VAL public input contract differs')
    maximum = control['splits']['train']['token_lengths']['target']['max']
    if type(maximum) is not int or maximum < 1 or own['splits']['train']['token_lengths']['target']['max'] > maximum:
        raise ValueError('A common bound from the longer RQ TRAIN answers is required')
    cap = 256 * math.ceil(maximum / 256)
    ids_path = owned(own['population_manifest']) / 'validation_traj_ids.npy'
    evidence.check(ids_path, own['source_sha256'][str(ids_path)])
    ids = np.load(ids_path, allow_pickle=False)
    corpus = SimpleNamespace(record=own, evidence=evidence, source={'ids': {'validation': ids}})
    tokenizer = AutoTokenizer.from_pretrained(folder / 'tokenizer', local_files_only=True, trust_remote_code=False)
    if (len(tokenizer) != own['vocabulary_size'] or cap + own['splits']['validation']['token_lengths']['prefix']['max']
            > own['context_capacity']):
        raise ValueError('Vocabulary or fixed VAL capacity differs')
    return own, control, cap, InferencePopulation(corpus, 'validation'), tokenizer


def trained_inputs(a, evidence):
    r = verify.check_run(a.sft_run, a.sft_sha256, evidence)
    evidence.check(a.terminal, a.terminal_sha256)
    terminal = json.loads(a.terminal.read_bytes())
    required(terminal, dict(kind=verify.KIND, status='passed', seed=42, sft_run=str(a.sft_run),
                            source_run_sha256=a.sft_sha256, corpus_sha256=r['corpus_sha256'],
                            city=r['city'], variant=r['variant'], quantizer=r['quantizer'],
                            test_dispatch_allowed=False))
    verify_code(terminal, evidence, paths=code_paths(verify.__file__))
    if (terminal['training_audit']['final_adapter_equals_epoch2'] is not True
            or terminal['training_audit']['optimizer_layout_verified'] is not True
            or terminal['synthetic_cache_probe']['finite_logits'] is not True):
        raise ValueError('Own complete training stream and cache probe required')
    return r, terminal


def infer(a, evidence, r):
    trained, terminal = trained_inputs(a, evidence)
    own, _, cap, population, tokenizer = prepare_population(trained, evidence)
    adapter, exported, vocab = load_final_adapter(a.sft_run, trained, evidence)
    if (exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or bind_base(evidence) != trained['base_model_files_sha256']):
        raise ValueError('Frozen source model vocabulary or base changed')
    for path in (a.sft_run/'run.json', a.sft_run/'adapter/adapter_model.safetensors', a.sft_run/'adapter/tokenizer.json'):
        if terminal['source_sha256'][str(path)] != evidence.hashes[str(path)]:
            raise ValueError('Inference adapter differs from the terminal audit')
    r.update(city=trained['city'], variant=trained['variant'], quantizer=trained['quantizer'],
             sft_run=str(a.sft_run), sft_sha256=a.sft_sha256, terminal=str(a.terminal),
             terminal_sha256=a.terminal_sha256, corpus_sha256=trained['corpus_sha256'],
             control_corpus_sha256=trained['control_corpus_sha256'], max_new_tokens=cap,
             batch_size=BATCH_SIZE, requested_unique_samples=len(population))
    model = load_adapter_exact(restore_model(trained, vocab), adapter)
    road_ids = tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(own['num_roads'])])
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        r['_gpu_started'] = time.monotonic()
        infer_population(model.to(device), population, tokenizer, capacity=cap,
                         context_capacity=own['context_capacity'], road_ids=road_ids,
                         device=device, output=a.output, record=r)


def rows_to_decode(a, original, population, tok, evidence):
    n = len(population)
    shard_names(original, a.inference, n, journal=True)
    pin_owned_files(evidence, a.inference, {**original['output_sha256'], 'run.json': a.inference_sha256})
    requests = [x for batch in population.batches() for x in batch]
    raw = []
    for shard in original['shards']:
        table = pq.read_table(shard['path'])
        if table.schema != GENERATION_SCHEMA or table.num_rows != shard['rows']:
            raise ValueError('Unexpected sealed prediction schema')
        raw.extend(table.to_pylist())
    wrapper = _FrozenPredictionTokenizer(tok)
    for row, request in zip(raw, requests, strict=True):
        required(row, {k: request[k] for k in ('traj_id', 'prefix_tokens', 'match_status', 'given_route')})
        validate_raw_row(row, wrapper, original)
    journal = audit_batch_journal(a.inference/'batches.jsonl', original, raw)
    return raw, journal


def score(a, evidence, r):
    path = a.inference/'run.json'
    evidence.check(path, a.inference_sha256)
    original = json.loads(path.read_bytes())
    required(original, dict(kind=INFERENCE_KIND, operation='infer', status='completed',
                            task='given_route', split='validation', seed=42,
                            test_dispatch_allowed=False, selected_unique_coverage=True))
    verify_code(original, evidence, paths=sorted(set(code_paths(__file__)) | set(EXTRAS)))
    a.sft_run, a.sft_sha256 = owned(original['sft_run']), original['sft_sha256']
    a.terminal, a.terminal_sha256 = owned(original['terminal']), original['terminal_sha256']
    trained, _ = trained_inputs(a, evidence)
    own, control, cap, population, tok = prepare_population(trained, evidence)
    required(original, dict(city=trained['city'], variant=trained['variant'], quantizer=trained['quantizer'],
                            max_new_tokens=cap, completed_samples=len(population),
                            requested_unique_samples=len(population), corpus_sha256=trained['corpus_sha256']))
    raw, audit = rows_to_decode(a, original, population, tok, evidence)
    city, variant = trained['city'], trained['variant']
    manifest = owned(own['population_manifest'])
    rq_run = owned(control['model_provenance']['training_run'])
    model, source, _ = load_terminal_pilot10(rq_run, city=city, variant=variant, manifest_path=manifest)
    decoder_type = EmittedDecoder
    if own['quantizer'] != 'rq':
        proof = own['model_provenance']
        opts = SimpleNamespace(city=city, variant=variant, manifest=manifest, tokenizer=rq_run,
                               equant_run=owned(proof['producer']), equant_sha256=proof['run_sha256'])
        model, method, _ = load_arm(opts, source, population.ids)
        if method != own['quantizer']:
            raise ValueError('Quantizer output requires its own exact decoder')
        decoder_type = SingleCodeEmittedDecoder
    network = source['data']/'rn/edge_info.csv'
    source['evidence'].check(network, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(network)
    decoder = decoder_type(model, roads, source['cfg']['mbr'], source['prepared']['normalization'],
                           city=city, variant=variant)
    decoded = []
    out = a.output/'decoded'
    out.mkdir()
    for i, start in enumerate(range(0, len(raw), 1024)):
        rows = [decode_row(row, decoder) for row in raw[start:start+1024]]
        shard = out/f'chunk_{i:06d}.parquet'
        write_prediction_shard(shard, rows, DECODE_SCHEMA)
        evidence.check(shard)
        decoded.extend(rows)
    reference = reference_rows(source, 'validation')
    metrics = score_generated_population(reference, decoded, roads, city)
    dump_json(a.output/'metrics.json', metrics)
    pin(evidence, source['evidence'].hashes)
    r.update(city=city, variant=variant, quantizer=trained['quantizer'], prediction_audit=audit,
             source_inference_sha256=a.inference_sha256, metrics_sha256=sha256(a.output/'metrics.json'),
             requested=len(population), metrics=metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--operation', required=True, choices=('infer', 'score'))
    for name in ('sft-run', 'terminal', 'inference', 'output'):
        p.add_argument('--' + name, type=owned, required=name == 'output')
    for name in ('sft', 'terminal', 'inference'):
        p.add_argument('--' + name + '-sha256')
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    use_gpu = a.operation == 'infer'
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != (str(a.gpu) if use_gpu else '')
            or (use_gpu and (a.gpu is None or a.gpu < 0 or not all(
                (a.sft_run, a.sft_sha256, a.terminal, a.terminal_sha256))))
            or (not use_gpu and not (a.inference and a.inference_sha256))):
        p.error('Match visibility and provide the independently verified source')
    torch.set_num_threads(2 if use_gpu else 1)
    a.output.mkdir(parents=True, exist_ok=False)
    code = {path: sha256(ROOT/path) for path in sorted(set(code_paths(__file__)) | set(EXTRAS))}
    r = dict(kind=INFERENCE_KIND if use_gpu else EVALUATION_KIND, operation=a.operation,
             status='running', seed=42, test_dispatch_allowed=False, formal_hypothesis_result=False,
             data_fraction=.1, split='validation', task='given_route', gpu=a.gpu, git_revision=revision(),
             source_code_sha256=code, started_utc=utcnow(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    evidence = Evidence()
    dump_json(a.output/'run.json', r)
    try:
        (infer if use_gpu else score)(a, evidence, r)
        evidence.recheck()
        if any(sha256(ROOT/path) != digest for path, digest in code.items()):
            raise ValueError('Quantizer inference/evaluator source changed')
        r.update(status='completed', source_sha256=evidence.hashes)
    except BaseException as error:
        r.update(status='failed', error=repr(error))
        raise
    finally:
        start = r.pop('_gpu_started', None)
        r.update(finished_utc=utcnow(), gpu_hours=(time.monotonic()-start)/3600 if start is not None else 0)
        dump_json(a.output/'run.json', r)


if __name__ == '__main__':
    main()
