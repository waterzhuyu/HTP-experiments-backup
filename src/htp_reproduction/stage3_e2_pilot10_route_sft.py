"""Fit only the matched E2 route corpus with the existing Qwen3 LoRA engine."""
import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import PortableTrainDataset, REFERENCE, REFERENCE_SHA, preflight
from .stage2_pilot10_sft_run import engineering, fit_full
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_sft_run import update_budget
from .stage2_text import TaskCollator
from .stage3_e2_pilot10_route_corpus import BASE_MODEL, KIND as CORPUS_KIND, REPRESENTATIONS, alphabet
from .stage3_e5_pilot10_training import code_paths, verify_code


DOMAINS = ('chengdu', 'porto', 'porto_west', 'porto_east')
KIND = 'stage3_e2_pilot10_qwen_route_sft'
CORPUS_ENTRY = ROOT / 'src/htp_reproduction/stage3_e2_pilot10_route_corpus.py'


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def bind_artifact(root, path, manifest, e):
    path = Path(path).resolve()
    relative = str(path.relative_to(root))
    e.check(path, manifest['output_sha256'][relative])
    return path


def bind_base(e):
    e.check(REFERENCE, REFERENCE_SHA)
    standard = e.record(REFERENCE)['checkpoint_contract']
    if str(BASE_MODEL) != standard['base_model']:
        raise ValueError('Same fixed Qwen3 weight folder required')
    digests = standard['base_model_files_sha256']
    candidates = {p.name for p in BASE_MODEL.iterdir()
                  if p.is_file() and p.suffix in {'.json', '.safetensors', '.txt', '.model'}}
    if candidates != set(digests):
        raise ValueError('Frozen base file inventory differs')
    for name, digest in digests.items():
        e.check(BASE_MODEL / name, digest)
    return digests


def corpus_inputs(a, e, record):
    e.check(a.corpus / 'run.json', a.corpus_sha256)
    manifest = e.record(a.corpus / 'run.json')
    if any(manifest.get(k) != v for k, v in dict(kind=CORPUS_KIND, status='completed', seed=42,
            population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False, base_model=str(BASE_MODEL)).items()):
        raise ValueError('Complete own E2 route corpus required')
    corpus_sources = set(code_paths(CORPUS_ENTRY)) | {f'src/htp_reproduction/{name}.py' for name in (
        'stage2_task_corpus', 'stage2_pilot10_task_corpus', 'stage2_text', 'stage3_e2_pilot10_content',
        'stage3_e2_pilot10_od_routes', 'stage3_e2_pilot10_porto_regions')}
    verify_code(manifest, e, paths=sorted(corpus_sources))
    block = manifest['domains'][a.domain]
    city = block['city']
    is_region = a.domain in ('porto_west', 'porto_east')
    identity_name = a.domain.split('_')[-1] + '_train_ids.npy' if is_region else 'train_traj_ids.npy'
    prefix = 'stage3_e2_pilot10_porto_d5_regions_' if is_region else f'stage234_{city}_pilot10_population_'
    candidates = [(Path(k), v) for k, v in manifest['source_sha256'].items()
                  if Path(k).name == identity_name and Path(k).parent.name.startswith(prefix)]
    if len(candidates) != 1:
        raise ValueError('Canonical TRAIN identity from the frozen corpus source is required')
    ids_file, ids_sha = candidates[0]
    e.check(ids_file, ids_sha)
    ids = np.load(ids_file, allow_pickle=False)
    pairing = block['pairing']['train']
    if ids.dtype != np.int64 or len(ids) != pairing['paired_rows'] or not np.all(np.diff(ids) > 0):
        raise ValueError('Complete canonical TRAIN IDs required')
    arm = block['arms'][a.representation]
    for shard in arm['train']['shards']:
        fixed = bind_artifact(a.corpus, shard['path'], manifest, e)
        if e.hashes[str(fixed)] != shard['sha256']:
            raise ValueError('TRAIN shard digest disagrees with paired corpus')
    corpus = SimpleNamespace(record=dict(splits=arm), evidence=e)
    dataset = PortableTrainDataset(corpus, ids)
    actual_supervised = int(dataset.target_tokens.sum())
    if (actual_supervised != pairing[{'raw': 'raw_supervised_tokens', 'factors': 'factor_supervised_tokens'}[a.representation]]
            or (dataset.target_tokens < 4).any() or (dataset.prefix_tokens < 1).any()
            or ((dataset.target_tokens + dataset.prefix_tokens) > manifest['max_context']).any()):
        raise ValueError('Exact complete, untruncated TRAIN token accounting required')
    ref = manifest['vocabularies'][f'{city}/{a.representation}']
    folder = Path(ref['path']).resolve()
    prefix = str(folder.relative_to(a.corpus)) + '/'
    for name in manifest['output_sha256']:
        if name.startswith(prefix):
            bind_artifact(a.corpus, a.corpus / name, manifest, e)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    vocabulary = e.record(folder / 'vocabulary.json')
    roads = manifest['vocabularies'][f'{city}/raw']['route_symbols']
    expected = alphabet(a.representation, roads)
    if (vocabulary['added_tokens'] != expected or tokenizer.convert_tokens_to_ids(expected) != vocabulary['added_ids']
            or vocabulary['vocabulary_size'] != len(tokenizer) or tokenizer.eos_token_id != 151645
            or tokenizer.pad_token_id != tokenizer.eos_token_id):
        raise ValueError('Actual E2 Qwen trainable alphabet differs')
    record.update(city=city, population_train_ids_sha256=ids_sha, training_config=CONFIG.copy(),
                  corpus_git=manifest['git_revision'], paired_prompt_sha256=pairing['prefix_sha256'],
                  budget=update_budget(len(dataset)), data_order=dataset.order_evidence,
                  per_epoch_target_tokens=actual_supervised,
                  per_epoch_unpadded_context_tokens=int((dataset.prefix_tokens + dataset.target_tokens).sum()),
                  vocabulary=dict(path=str(folder), added_token_count=vocabulary['added_token_count'],
                                  vocabulary_size=len(tokenizer)), base_model_files_sha256=bind_base(e))
    preflight(a, record, corpus, dataset, tokenizer)
    return dataset, tokenizer, vocabulary


def contract(record):
    fields = ('domain', 'representation', 'corpus_sha256', 'corpus_git', 'population_train_ids_sha256',
              'paired_prompt_sha256', 'training_config', 'budget', 'per_epoch_target_tokens', 'base_model_files_sha256')
    return {key: record[key] for key in fields}


def train(a, record, e, dataset, tokenizer, vocabulary):
    output = a.output
    binding = contract(record)
    if a.mode == 'full':
        folder = owned(a.engineering_run)
        tested = e.record(folder / 'run.json')
        if (tested.get('kind') != KIND or tested.get('mode') != 'engineering' or tested.get('status') != 'completed'
                or not tested.get('checkpoint_replay', {}).get('passed') or tested.get('gpu') != a.gpu
                or contract(tested) != binding):
            raise ValueError('Passed own-arm checkpoint replay on the same CUDA card required')
        verify_code(tested, e, paths=code_paths(__file__))
        record['engineering_run_sha256'] = e.hashes[str(folder / 'run.json')]
    record['launch_idle_recheck'] = idle_unreserved(a.gpu)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    record['_gpu_clock'] = time.monotonic()
    record.update(gpu_started_utc=utcnow(), device_name=torch.cuda.get_device_name(device))
    dump_json(output / 'run.json', record)
    model, record['model'] = build_model(BASE_MODEL, vocabulary, device)
    optimizer, scheduler = make_optimizer(model, record['budget']['total_updates'])
    collator = TaskCollator(tokenizer.pad_token_id)
    if a.mode == 'full':
        fit_full(model, optimizer, scheduler, dataset, collator, device, output, binding, record)
    else:
        path, rows, second, expected = engineering(model, optimizer, scheduler, dataset, collator,
                                                   device, output, binding, record)
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = build_model(BASE_MODEL, vocabulary, device)
        optimizer, scheduler = make_optimizer(model, record['budget']['total_updates'])
        progress = restore_checkpoint(path, model, optimizer, scheduler, contract=binding)
        if progress != dict(global_step=1, mode='engineering'):
            raise ValueError('Wrong engineering checkpoint update')
        replay = train_update(model, optimizer, scheduler, rows, collator, device)
        obtained = adapter_state(model)
        if set(expected) != set(obtained):
            raise ValueError('Replay parameter names differ')
        max_error = max(float((expected[k] - obtained[k]).abs().max()) for k in expected)
        fails = sum(not torch.allclose(expected[k], obtained[k], rtol=2e-4, atol=2e-6) for k in expected)
        passed = not fails and math.isclose(replay['loss'], second['loss'], rel_tol=2e-4, abs_tol=2e-4)
        record['checkpoint_replay'] = dict(passed=passed, checked_tensors=len(expected),
                                          differing_tensors=fails, max_absolute_error=max_error,
                                          expected_loss=second['loss'], observed_loss=replay['loss'])
        record.update(optimizer_steps=2, physical_optimizer_updates=3, engineering_only=True)
        if not passed:
            raise ValueError('Own-arm numerical replay exceeded the registered tolerance')
    adapter = output / 'adapter'
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    dump_json(adapter / 'vocabulary.json', vocabulary)
    record.update(adapter=str(adapter), adapter_sha256={
        str(p.relative_to(adapter)): sha256(p) for p in adapter.rglob('*') if p.is_file()},
        peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--corpus-sha256', required=True)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    parser.add_argument('--representation', choices=REPRESENTATIONS, required=True)
    parser.add_argument('--mode', choices=('preflight', 'engineering', 'full'), required=True)
    parser.add_argument('--engineering-run', type=Path)
    parser.add_argument('--gpu', type=int)
    a = parser.parse_args()
    cpu = a.mode == 'preflight'
    expected_devices = '' if cpu else str(a.gpu)
    if cpu != (a.gpu is None) or os.environ.get('CUDA_VISIBLE_DEVICES') != expected_devices:
        parser.error('Explicit matching visible GPU or empty CPU visibility required')
    if (a.engineering_run is not None) != (a.mode == 'full'):
        parser.error('Matching engineering receipt required only for full mode')
    a.corpus, a.output = owned(a.corpus), owned(a.output)
    torch.set_num_threads(1 if cpu else 2)
    e = Evidence()
    paths = code_paths(__file__)
    source = {p: sha256(ROOT / p) for p in paths}
    a.output.mkdir(parents=True, exist_ok=False)
    r = dict(kind=KIND, mode=a.mode, status='running', domain=a.domain, representation=a.representation,
             seed=42, host=socket.gethostname(), gpu=a.gpu, sdpa_backend='math', population_policy=POLICY,
             data_fraction=.1, test_dispatch_allowed=False, actual_token_budget_matched=False,
             scope='Route-only E2 Qwen SFT; conditional trajectory/GPS scoring not measured here',
             corpus=str(a.corpus), corpus_sha256=a.corpus_sha256, git_revision=revision(),
             source_code_sha256=source, started_utc=utcnow(), output=str(a.output),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output / 'run.json', r)
    try:
        dataset, tokenizer, vocabulary = corpus_inputs(a, e, r)
        if not cpu:
            with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
                train(a, r, e, dataset, tokenizer, vocabulary)
        e.recheck()
        if any(sha256(ROOT / p) != h for p, h in source.items()):
            raise ValueError('Qwen training source changed during run')
        r.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock', None)
        r.update(finished_utc=utcnow(), gpu_hours=0 if clock is None else (time.monotonic() - clock) / 3600.)
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
