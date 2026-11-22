"""E5 pilot10 VAL: sealed public inputs, GPU inference, and independent CPU scoring."""

import argparse
import ast
import inspect
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, GenerationConfig

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import CITY_COUNTS, Evidence
from .stage234_pilot10 import POLICY
from .stage2_destination_evaluate import evaluate_rows
from .stage2_generation_decode_run import DECODE_SCHEMA, decode_row
from .stage2_generation_metrics import score_generated_population
from .stage2_inference_core import (
    BATCH_SIZE, DESTINATION_SCHEMA, GENERATION_SCHEMA, InferencePopulation, generation_config,
    model_batch, write_prediction_shard,
)
from .stage2_pilot10_destination_evaluate import selected_evaluation_labels
from .stage2_pilot10_generation_evaluate import reference_rows
from .stage2_pilot10_inference_run import infer_population as infer_portable_population
from .stage2_pilot10_portable_evaluate import PortablePredictions, required, shard_names
from .stage2_pilot10_prediction_source import audit_batch_journal, validate_destination_row, validate_raw_row
from .stage2_pilot10_sft_source import pin_owned_files, validate_adapter_config
from .stage2_pilot10_task_corpus import pin
from .stage2_sft_core import build_model
from .stage2_sft_source import finite_adapter, load_adapter_exact
from .stage3_e5_decoded_source import validate_decoded_support
from .stage3_e5_inference_run import DESTINATION_POLICY, infer_population
from .stage3_e5_io import E5EmittedDecoder
from . import stage3_e5_pilot10_baseline as baseline
from . import stage3_e5_pilot10_cost as cost
from .stage3_e5_pilot10_encoding import load_model
from . import stage3_e5_pilot10_math_sft as train
from .stage3_e5_pilot10_sft_preflight import BASE_MODEL, SOURCES as PRE_SOURCES
from .stage3_e5_pilot10_task_corpus import SOURCES as CORPUS_SOURCES
from .stage3_e5_pilot10_training import LAYOUTS, code_paths, verify_code
from . import verify_stage3_e5_pilot10_math_sft as terminal
from .verify_stage3_e5_pilot10_task_corpus import SOURCES as TASK_TERMINAL_SOURCES


KIND = 'stage3_e5_pilot10_val'
VIEWS = {'given_route': 'full_native', 'destination': 'prefix80'}
METRIC_ASSETS = {'third_party/htp/stage3_traj_generation.py', 'third_party/htp/stage4_evaluation.py'}


def sources():
    return sorted(set(code_paths(__file__)) | METRIC_ASSETS)


def read_bound(path, digest, evidence):
    evidence.check(path, digest)
    return json.loads(path.read_bytes())


def common_cap(evidence):
    maxima = {}
    for city, counts in CITY_COUNTS.items():
        stem = f'stage3_{city}_e5_pilot10_train_cost'
        receipt = ROOT/'artifacts'/'checks'/f'{stem}_terminal_seed42_attempt1'/'run.json'
        checked = evidence.record(receipt)
        folder = cost.owned(Path(checked['source_run']))
        path = folder/'run.json'
        sampled_train = counts['train']//10
        required(checked, dict(kind='stage3_e5_pilot10_train_layout_cost_verification', status='passed',
                              city=city, seed=42, selected_train_rows=sampled_train, all_cost_arrays_replayed=True,
                              test_dispatch_allowed=False))
        verify_code(checked, evidence, paths=cost.code_paths())
        record = read_bound(path, checked['producer_run_sha256'], evidence)
        required(record, dict(kind=cost.KIND, status='completed', city=city, seed=42,
                              variants=list(cost.VARIANTS), selected_train_rows=sampled_train,
                              processed_rows=sampled_train, git_revision=checked['producer_git'],
                              test_dispatch_allowed=False))
        verify_code(record, evidence, paths=cost.code_paths())
        array = folder/'train_layout_costs.npz'
        evidence.check(array, record['output_sha256'][array.name])
        with np.load(array, allow_pickle=False) as npz:
            lengths = npz['target_tokens']
        if (lengths.shape != (sampled_train, len(cost.VARIANTS)) or lengths.dtype.kind not in 'iu'
                or (lengths <= 0).any()):
            raise ValueError('Complete selected TRAIN token counts required')
        maxima[city] = {}
        for layout in LAYOUTS:
            top = int(lengths[:, cost.VARIANTS.index(layout)].max())
            if record['summary']['layouts'][layout]['target_tokens']['max'] != top:
                raise ValueError('Cost arrays and verified TRAIN maximum disagree')
            maxima[city][layout] = top
    return 256*math.ceil(max(max(row.values()) for row in maxima.values())/256), maxima


def inputs(a, evidence):
    pre = read_bound(a.preflight/'run.json', a.preflight_sha256, evidence)
    required(pre, dict(kind='stage3_e5_pilot10_sft_cpu_preflight', status='completed', seed=42,
                      population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False))
    verify_code(pre, evidence, paths=PRE_SOURCES)
    opts = train.source_arguments(pre, a.preflight)
    corpus_path = opts.corpus
    manifest_path = corpus_path/'run.json'
    manifest = read_bound(manifest_path, pre['source_task_run_sha256'], evidence)
    normal = {k: pre[k] for k in ('city', 'layout', 'task', 'model_provenance', 'population_manifest')}
    required(manifest, dict(kind='stage3_e5_pilot10_task_corpus', status='completed', seed=42,
        counts=pre['task_counts'], view=VIEWS[opts.task], test_dispatch_allowed=False, **normal))
    verify_code(manifest, evidence, paths=CORPUS_SOURCES)
    proof_path = opts.verification/'run.json'
    proof = read_bound(proof_path, pre['terminal_verification_sha256'], evidence)
    required(proof, dict(kind='stage3_e5_pilot10_task_terminal_verification', status='passed',
                         source_run_sha256=pre['source_task_run_sha256'], test_dispatch_allowed=False, **{
                             k: pre[k] for k in ('city', 'layout', 'task', 'model_provenance')}))
    verify_code(proof, evidence, paths=TASK_TERMINAL_SOURCES)
    val = manifest['splits']['validation']
    checked = proof['splits']['validation']
    if (checked['rows'] != val['samples'] or not checked['all_text_and_tokens_rebuilt']
            or not checked['all_answer_boundaries_verified'] or not checked['selected_unique_coverage']):
        raise ValueError('Exact certified pilot10 validation text and answer boundary required')
    files = manifest['output_sha256']
    for name in sorted(files):
        if name.startswith('tokenizer/') or name == 'shared_vocabulary.json':
            evidence.check(corpus_path/name, files[name])
    for i, spec in enumerate(val['shards']):
        name = f'validation/chunk_{i:06d}.parquet'
        path = corpus_path/name
        if Path(spec['path']) != path or spec['sha256'] != files[name]:
            raise ValueError('Foreign pilot10 validation shard')
        evidence.check(path, spec['sha256'])
    pop_path = opts.manifest/'run.json'
    pop_record = read_bound(pop_path, pre['source_sha256'][str(pop_path)], evidence)
    required(pop_record, dict(kind='stage234_pilot10_population', status='completed', seed=42,
                              city=opts.city, policy=POLICY))
    ids_path = opts.manifest/'validation_traj_ids.npy'
    evidence.check(ids_path, pop_record['output_sha256'][ids_path.name])
    ids = np.load(ids_path, allow_pickle=False)
    if (ids.shape != (val['samples'],) or ids.dtype.kind not in 'iu'
            or len(ids) != CITY_COUNTS[opts.city]['validation']//10 or (np.diff(ids) <= 0).any()):
        raise ValueError('Complete canonical selected validation IDs required')
    corpus = SimpleNamespace(path=corpus_path, evidence=evidence, record=manifest,
                             source={'ids': {'validation': ids}})
    population = InferencePopulation(corpus, 'validation')
    tokenizer = AutoTokenizer.from_pretrained(corpus_path/'tokenizer', local_files_only=True, trust_remote_code=False)
    vocabulary = json.loads((corpus_path/'shared_vocabulary.json').read_bytes())
    if (len(tokenizer) != manifest['vocabulary']['vocabulary_size']
            or len(tokenizer) != vocabulary['vocabulary_size']
            or tokenizer.convert_tokens_to_ids(vocabulary['added_tokens']) != vocabulary['added_ids']
            or tokenizer.pad_token_id != tokenizer.eos_token_id):
        raise ValueError('Exact certified E5 vocabulary and tokenizer are required')
    cap, maxima = common_cap(evidence) if opts.task == 'given_route' else (1, None)
    return pre, opts, population, tokenizer, vocabulary, cap, maxima, manifest['context_capacity']


def own_training(a, pre, evidence):
    training = read_bound(a.sft_run/'run.json', a.sft_sha256, evidence)
    expected = {k: pre[k] for k in ('city', 'layout', 'task')}
    required(training, dict(kind=train.KIND, status='completed', mode='full', completed_epochs=2,
                           all_selected_training_completed=True, seed=42, full_dispatch_allowed=False,
                           preflight=str(a.preflight), preflight_sha256=a.preflight_sha256,
                           sdpa_backend='math', test_dispatch_allowed=False, **expected))
    proof = read_bound(a.terminal, a.terminal_sha256, evidence)
    required(proof, dict(kind=terminal.KIND, status='passed', sft_run=str(a.sft_run),
                         source_run_sha256=a.sft_sha256, source_git_revision=training['git_revision'],
                         input_contract=training['contract'], test_dispatch_allowed=False, **expected))
    verify_code(training, evidence, paths=code_paths(train.__file__))
    verify_code(proof, evidence, paths=code_paths(terminal.__file__))
    required(proof['training_audit'], dict(final_adapter_equals_epoch2=True, optimizer_layout_verified=True,
        canonical_train_visits=2*pre['selected_train_rows'], verified_updates=pre['budget']['total_updates']))
    required(proof['synthetic_probe'], dict(finite_logits=True, no_real_trip_or_target_input=True))
    adapter_dir = a.sft_run/'adapter'
    required(training, dict(adapter=str(adapter_dir)))
    pin_owned_files(evidence, adapter_dir, training['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json', 'tokenizer.json'))
    if any(proof['source_sha256'].get(str(adapter_dir/name)) != digest
           for name, digest in training['adapter_sha256'].items()):
        raise ValueError('Training and terminal certify different adapter bytes')
    return training


def completed_adapter(a, pre, evidence, vocabulary, *, load):
    if a.baseline_equivalence is None:
        training = own_training(a, pre, evidence)
    else:
        proof = read_bound(a.baseline_equivalence, a.baseline_equivalence_sha256, evidence)
        required(proof, dict(kind=baseline.KIND, status='passed', layout='road_only', seed=42,
            preflight=str(a.preflight), preflight_sha256=a.preflight_sha256,
            city=pre['city'], task=pre['task'], e5_corpus_sha256=pre['source_task_run_sha256'],
            rows_compared=pre['task_counts'], exact_all_columns=True, exact_shared_tokenizer=True,
            tokenizer_checkpoint_sha256=pre['model_provenance']['checkpoint_sha256'],
            test_dispatch_allowed=False))
        verify_code(proof, evidence, paths=code_paths(baseline.__file__))
        training = baseline.old_adapter(a, pre, proof, evidence)
    adapter_dir = a.sft_run/'adapter'
    if json.loads((adapter_dir/'shared_vocabulary.json').read_bytes()) != vocabulary:
        raise ValueError('Adapter shared vocabulary differs')
    for name, checksum in pre['base_model_files_sha256'].items():
        evidence.check(BASE_MODEL/name, checksum)
    if not load:
        return None
    model, details = build_model(BASE_MODEL, vocabulary, torch.device('cpu'))
    if details != training['model']:
        raise ValueError('Certified Qwen parameter layout changed')
    validate_adapter_config(model, adapter_dir)
    adapter = load_file(str(adapter_dir/'adapter_model.safetensors'), device='cpu')
    finite_adapter(adapter)
    return load_adapter_exact(model, adapter)


def predictions(a, scope, population, tokenizer, evidence):
    raw = read_bound(a.inference/'run.json', a.inference_sha256, evidence)
    required(raw, dict(kind=KIND, mode='infer', status='completed', batch_size=BATCH_SIZE,
                       completed_samples=len(population), full_unique_coverage=True, **scope))
    verify_code(raw, evidence, paths=sources())
    base = GenerationConfig.from_pretrained(BASE_MODEL, local_files_only=True)
    required(raw, dict(inherited_base_generation_config=base.to_dict()))
    if population.task == 'given_route':
        config = generation_config(SimpleNamespace(generation_config=base), tokenizer, raw['max_new_tokens'])
        required(raw, dict(generation_config=config.to_dict()))
        schema = GENERATION_SCHEMA
    else:
        required(raw, dict(classification_policy=DESTINATION_POLICY))
        schema = DESTINATION_SCHEMA
    shard_names(raw, a.inference, len(population), journal=True)
    pinned = raw['output_sha256'] | {'run.json': a.inference_sha256}
    pin_owned_files(evidence, a.inference, pinned)
    expected = iter(row for batch in population.batches() for row in batch)
    rows = []
    for spec in raw['shards']:
        path = Path(spec['path'])
        evidence.check(path, spec['sha256'])
        table = pq.read_table(path)
        if table.num_rows != spec['rows'] or not table.schema.equals(schema, check_metadata=False):
            raise ValueError('Raw prediction schema or count differs')
        for row in table.to_pylist():
            prefix = next(expected, None)
            keys = ('traj_id', 'prefix_tokens', 'match_status')
            if prefix is None or any(row[k] != prefix[k] for k in keys):
                raise ValueError('Raw output differs from the authenticated public request')
            if population.task == 'given_route':
                if row['given_route'] != prefix['given_route']:
                    raise ValueError('Saved given route differs from input')
                validate_raw_row(row, tokenizer, raw)
            else:
                validate_destination_row(row, population.num_roads)
            rows.append(row)
    if next(expected, None) is not None:
        raise ValueError('Incomplete saved prediction population')
    return raw, rows


def portable_destination(a, scope, population, tokenizer, evidence):
    """Authenticate archived one-position rankings against the actual E5 requests."""
    if (scope['layout'] != 'road_only' or population.task != 'destination'
            or a.baseline_equivalence is None or scope['max_new_tokens'] != 1):
        raise ValueError('Portable prediction reuse requires the certified one-position E5 road baseline')
    proof = read_bound(a.baseline_equivalence, a.baseline_equivalence_sha256, evidence)
    required(proof, dict(snapshot_sha256=a.portable_snapshot_sha256))
    source = inspect.getsource(infer_portable_population)
    # The two runners use different names for the identical terminal coverage field.
    source = source.replace('selected_unique_coverage', 'full_unique_coverage').replace(
        'Incomplete/reordered pilot10 predictions', 'Incomplete/reordered E5 predictions')
    if ast.dump(ast.parse(source)) != ast.dump(ast.parse(inspect.getsource(infer_population))):
        raise ValueError('Archived E3 and E5 inference loops differ')
    for name in ('model_batch', 'destination_batch'):
        if infer_portable_population.__globals__[name] is not infer_population.__globals__[name]:
            raise ValueError('Archived and E5 batch or ranking implementation differs')

    archived = PortablePredictions(SimpleNamespace(
        inference_run=a.inference, inference_sha256=a.inference_sha256,
        sft_verification=a.terminal, sft_verification_sha256=a.terminal_sha256,
        snapshot=a.portable_snapshot, snapshot_sha256=a.portable_snapshot_sha256))
    raw = archived.record
    required(raw, dict(city=scope['city'], task='destination', variant='E3-c',
        source_sft_run_sha256=scope['sft_sha256'], source_task_run_sha256=proof['e3_corpus_sha256'],
        terminal_verification_sha256=scope['terminal_sha256'], context_capacity=scope['context_capacity'],
        max_new_tokens=1, sdpa_backend=scope['sdpa_backend'], classification_policy=DESTINATION_POLICY))
    if (raw['gpu_hours'] <= 0 or raw['model_provenance']['checkpoint_sha256'] !=
            scope['model_provenance']['checkpoint_sha256']):
        raise ValueError('Original GPU ranking or native tokenizer receipt differs')
    if (archived.population.num_roads != population.num_roads or len(archived.tokenizer) != len(tokenizer)
            or any(old != new for old, new in zip(archived.population.batches(), population.batches(), strict=True))):
        raise ValueError('Original and E5 canonical request tensors differ')
    rows = [row for chunk in archived.chunks() for row in chunk]
    pin(evidence, archived.evidence.hashes)
    return raw, rows


def cpu_score(a, record, scope, opts, population, tokenizer, evidence):
    if a.portable_snapshot is None:
        raw, rows = predictions(a, scope, population, tokenizer, evidence)
    else:
        raw, rows = portable_destination(a, scope, population, tokenizer, evidence)
        record.update(prediction_origin='existing_exact_e3c_gpu_destination',
                      original_prediction_git_revision=raw['git_revision'],
                      original_prediction_gpu_hours=raw['gpu_hours'],
                      validation_model_calls=0)
    record.update(prediction_audit=audit_batch_journal(a.inference/'batches.jsonl', raw, rows),
                  inference_sha256=a.inference_sha256)
    # Load reference assets only after the complete raw inference is authenticated.
    model, source, _, proof, _ = load_model(opts)
    if proof != scope['model_provenance']:
        raise ValueError('Native tokenizer differs from the fitted representation')
    for name, digest in source['evidence'].hashes.items():
        evidence.check(name, digest)
    if opts.task == 'destination':
        targets, reps, unseen = selected_evaluation_labels(opts.labels, source)
        result = evaluate_rows((rows,), targets, reps)
        record.update(unseen_target_road_count=unseen, gps_decode_executed=False)
        return result
    path = source['data']/'rn/edge_info.csv'
    evidence.check(path, source['prepared']['source_sha256']['rn/edge_info.csv'])
    roads = pd.read_csv(path)
    norm = source['prepared']['normalization']
    if norm != source['population']['normalization']:
        raise ValueError('Own selected TRAIN normalization required for E5 decoding')
    decoder = E5EmittedDecoder(model, roads, source['cfg']['mbr'], norm, city=opts.city)
    folder = a.output/'decoded'
    folder.mkdir()
    shard_paths = []
    for at in range(0, len(rows), 1024):
        part = rows[at:at+1024]
        decoded = [decode_row(row, decoder) for row in part]
        for row, original in zip(decoded, part, strict=True):
            validate_decoded_support(row, original, num_roads=population.num_roads, city=opts.city)
        path = folder/f'chunk_{len(shard_paths):06d}.parquet'
        write_prediction_shard(path, decoded, DECODE_SCHEMA)
        evidence.check(path)
        shard_paths.append(path)
    # Read reference trajectories only after decoder outputs are sealed.
    decoded = [row for path in shard_paths for row in pq.read_table(path).to_pylist()]
    if len(decoded) != len(rows):
        raise ValueError('Complete sealed E5 decoded population required')
    refs = reference_rows(source, 'validation')
    result = score_generated_population(refs, decoded, roads, opts.city)
    record.update(gps_decode_executed=True, decode_status_counts=dict(Counter(row['status'] for row in decoded)),
                  decoded_shard_sha256={str(path): evidence.hashes[str(path)] for path in shard_paths})
    return result


def execute(a, record, evidence):
    pre, opts, population, tokenizer, vocabulary, cap, maxima, context_capacity = inputs(a, evidence)
    scope = dict(city=opts.city, layout=opts.layout, task=opts.task, model_provenance=pre['model_provenance'],
        preflight=str(a.preflight), preflight_sha256=a.preflight_sha256, seed=42, split='validation',
        data_fraction=.1, test_dispatch_allowed=False, requested_unique_samples=len(population),
        max_new_tokens=cap, context_capacity=context_capacity, train_maxima=maxima, sdpa_backend='math')
    record.update(scope)
    if a.mode == 'preflight':
        total = 0
        for rows in population.batches():
            batch = model_batch(rows, tokenizer, context_capacity=context_capacity,
                                reserved_output_tokens=cap, device=torch.device('cpu'))
            total += sum(batch['prefix_lengths'])
        record.update(public_prefix_tokens=total, validation_model_calls=0)
        return
    scope.update(sft_run=str(a.sft_run), sft_sha256=a.sft_sha256,
                 terminal=str(a.terminal), terminal_sha256=a.terminal_sha256,
                 adapter_origin='existing_exact_e3c' if a.baseline_equivalence else 'own_e5_fit',
                 baseline_equivalence_sha256=a.baseline_equivalence_sha256)
    record.update(scope)
    model = completed_adapter(a, pre, evidence, vocabulary, load=a.mode != 'score')
    if a.mode == 'adapter_check':
        ids = tokenizer.encode('Trajectory:', add_special_tokens=False)
        ids += tokenizer.convert_tokens_to_ids(['<road_0>', '<a_0>', '<b_0>', '<dur_0>'])
        token_ids = torch.tensor([ids])
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(input_ids=token_ids, attention_mask=torch.ones_like(token_ids),
                           use_cache=True, return_dict=True)
        if (result.logits.shape != (1, len(ids), len(tokenizer)) or not torch.isfinite(result.logits).all()
                or result.past_key_values is None or result.past_key_values.get_seq_length() != len(ids)):
            raise ValueError('Certified adapter failed CPU cache probe')
        record.update(synthetic_cache_probe_tokens=len(ids), validation_model_calls=0)
        return
    if a.mode == 'score':
        metrics = cpu_score(a, record, scope, opts, population, tokenizer, evidence)
        dump_json(a.output/'metrics.json', metrics)
        record['metrics_sha256'] = evidence.check(a.output/'metrics.json')
        return
    ids = tokenizer.convert_tokens_to_ids([f'<road_{i}>' for i in range(population.num_roads)])
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        record['launch_idle_recheck'] = idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        record['_gpu_clock'] = time.monotonic()
        record['batch_size'] = BATCH_SIZE
        infer_population(model.to(device), population, tokenizer, capacity=cap,
            context_capacity=context_capacity, road_ids=ids, device=device, output=a.output, record=record)
        torch.cuda.synchronize(device)
        record['gpu_hours'] = (time.monotonic()-record.pop('_gpu_clock'))/3600


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('preflight', 'adapter_check', 'infer', 'score'), required=True)
    for key in ('preflight', 'output', 'sft-run', 'terminal', 'inference', 'baseline-equivalence', 'portable-snapshot'):
        p.add_argument('--'+key, type=lambda x: cost.owned(Path(x)), required=key in ('preflight', 'output'))
    for key in ('preflight', 'sft', 'terminal', 'inference', 'baseline-equivalence', 'portable-snapshot'):
        p.add_argument('--'+key+'-sha256', required=key == 'preflight')
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    gpu = a.mode == 'infer'
    upstream = a.mode != 'preflight'
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != (str(a.gpu) if gpu else '')
            or gpu != (a.gpu is not None) or gpu and a.gpu < 0
            or any(bool(x) != upstream for x in (a.sft_run, a.sft_sha256, a.terminal, a.terminal_sha256))
            or any(bool(x) != (a.mode == 'score') for x in (a.inference, a.inference_sha256))
            or bool(a.baseline_equivalence) != bool(a.baseline_equivalence_sha256)
            or (not upstream and a.baseline_equivalence is not None)
            or bool(a.portable_snapshot) != bool(a.portable_snapshot_sha256)
            or (a.portable_snapshot is not None and (a.mode != 'score' or a.baseline_equivalence is None))):
        p.error('Explicit device, exact terminal for inference and scoring, and exact inference for scoring required')
    torch.set_num_threads(2 if gpu else 1)
    evidence = Evidence()
    rec = dict(kind=KIND, mode=a.mode, status='running', git_revision=revision(),
        formal_hypothesis_result=False, actual_budget_matched=False,
        source_code_sha256={n: sha256(ROOT/n) for n in sources()}, gpu=a.gpu, started_utc=train.utcnow(),
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output/'run.json', rec)
    try:
        execute(a, rec, evidence)
        verify_code(rec, evidence, paths=sources())
        evidence.recheck()
        rec.update(status='completed', source_sha256=evidence.hashes.copy())
    except BaseException:
        rec.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        start = rec.pop('_gpu_clock', None)
        rec['finished_utc'] = train.utcnow()
        rec.setdefault('gpu_hours', 0 if start is None else (time.monotonic()-start)/3600)
        dump_json(a.output/'run.json', rec)


if __name__ == '__main__':
    main()
