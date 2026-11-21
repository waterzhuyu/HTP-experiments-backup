"""Train the neutral or 32-code arm from verified paired route-only E-style data."""

import argparse
from datetime import datetime, timezone
import gc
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

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import BASE_MODEL, PortableTrainDataset, engineering, fit_full, preflight
from .stage2_pilot10_sft_data import training_token_accounting
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_sft_run import update_budget
from .stage2_text import TaskCollator
from .stage3_e2_pilot10_route_sft import bind_base
from . import stage3_e_style_pilot10_pairs as pairs
from .stage3_e5_pilot10_training import code_paths
from . import verify_stage3_e_style_pilot10_pairs as pair_check

KIND = 'stage3_e_style_pilot10_sft'
CONTRACT = ('city', 'variant', 'task', 'arm', 'corpus_sha256', 'verification_sha256', 'sdpa_backend',
            'config', 'base_model_files_sha256', 'budget', 'data_order', 'training_token_accounting',
            'paired_layout_and_answer_sha256')


def bind_inputs(a, report, e):
    corpus = pairs.checked_record(a.corpus/'run.json', a.corpus_sha256, e)
    provenance = dict(city=a.city, variant=a.variant, seed=pairs.SEED, test_dispatch_allowed=False)
    pairs.require(corpus, dict(provenance, kind=pairs.KIND, status='completed', task='given_route',
                               population_policy=POLICY, data_fraction=.1, full_dispatch_allowed=False))
    receipt = pairs.checked_record(a.verification, a.verification_sha256, e)
    pairs.require(receipt, dict(provenance, kind=pair_check.KIND, status='passed',
                                checked_run=str(a.corpus), checked_run_sha256=a.corpus_sha256))
    verify_code(receipt, e, sources=code_paths(pair_check.__file__))
    tokenizer, _, _ = pair_check.lexical_setup(a.corpus, corpus, e)
    vocabulary = e.record(a.corpus/'shared_vocabulary.json')
    population = owned(Path(corpus['population_manifest']))
    ids_path = population/'train_traj_ids.npy'
    e.check(ids_path, receipt['source_sha256'][str(ids_path)])
    ids = pairs.canonical_ids(population, 'train', e)
    refs = corpus['train']['arm_shards'][a.arm]
    for ref in refs:
        path = owned(Path(ref['path']))
        digest = corpus['output_sha256'][str(path.relative_to(a.corpus))]
        if digest != ref['sha256'] or digest != receipt['source_sha256'][str(path)]:
            raise ValueError('Training shard was outside verified matching')
    reader = SimpleNamespace(record={'splits': {'train': {'shards': refs}}}, evidence=e)
    dataset = PortableTrainDataset(reader, ids)
    accounting = training_token_accounting(dataset, 'given_route')
    expected = receipt['train']
    if (expected['rows'] != len(dataset) or expected['per_arm_target_tokens'] != int(dataset.target_tokens.sum())
            or expected['per_arm_context_tokens'] != int((dataset.prefix_tokens+dataset.target_tokens).sum())):
        raise ValueError('Fixed TRAIN budget differs from independent pair replay')
    report.update(config=CONFIG.copy(), budget=update_budget(len(dataset)), data_order=dataset.order_evidence,
                  training_token_accounting=accounting, base_model=str(BASE_MODEL),
                  base_model_files_sha256=bind_base(e), per_arm_context_tokens=expected['per_arm_context_tokens'],
                  per_arm_target_tokens=expected['per_arm_target_tokens'], selected_train_rows=len(dataset),
                  paired_layout_and_answer_sha256=expected['paired_layout_and_answer_sha256'],
                  endpoint_leakage_gate_passed=corpus['endpoint_leakage_gate_passed'],
                  validation=receipt['validation'], vocabulary_size=len(tokenizer))
    preflight(a, report, reader, dataset, tokenizer)
    return dataset, tokenizer, vocabulary


def bind_engineering(a, report, e, sources):
    path = owned(a.engineering_run)
    tested = e.record(path/'run.json')
    pairs.require(tested, dict(kind=KIND, mode='engineering', status='completed',
                               gpu=a.gpu, host=report['host'], output=str(path)))
    if (not tested.get('checkpoint_replay', {}).get('passed') or
            any(tested.get(field) != report[field] for field in CONTRACT)):
        raise ValueError('Exact arm/card and matched engineering replay required')
    verify_code(tested, e, sources=sources)
    report['engineering_run_sha256'] = e.hashes[str(path/'run.json')]


def fit(a, report, inputs):
    dataset, tokenizer, vocabulary = inputs
    contract = {field: report[field] for field in CONTRACT}
    report['launch_idle_recheck'] = idle_unreserved(a.gpu)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    report['_gpu_clock'] = time.monotonic()
    report['device'] = torch.cuda.get_device_name(device)
    model, report['model'] = build_model(BASE_MODEL, vocabulary, device)
    optimizer, scheduler = make_optimizer(model, report['budget']['total_updates'])
    collator = TaskCollator(tokenizer.pad_token_id)
    dump_json(a.output/'run.json', report)
    if a.mode == 'full':
        fit_full(model, optimizer, scheduler, dataset, collator, device, a.output, contract, report)
    else:
        path, rows, second, expected = engineering(model, optimizer, scheduler, dataset, collator,
                                                    device, a.output, contract, report)
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = build_model(BASE_MODEL, vocabulary, device)
        optimizer, scheduler = make_optimizer(model, report['budget']['total_updates'])
        progress = restore_checkpoint(path, model, optimizer, scheduler, contract=contract)
        if progress != dict(global_step=1, mode='engineering'):
            raise ValueError('Engineering replay checkpoint position differs')
        replay = train_update(model, optimizer, scheduler, rows, collator, device)
        actual = adapter_state(model)
        if set(expected) != set(actual) or any(
                not torch.allclose(expected[name], actual[name], rtol=2e-4, atol=2e-6) for name in expected):
            raise ValueError('Engineering replay changed the adapter state')
        if not math.isclose(second['loss'], replay['loss'], rel_tol=2e-4, abs_tol=2e-4):
            raise ValueError('Engineering replay changed the loss')
        report.update(optimizer_steps=2, physical_optimizer_updates=3, engineering_only=True,
                      all_selected_training_completed=False,
                      checkpoint_replay=dict(passed=True, tensors=len(actual), loss=replay['loss'],
                                             expected_loss=second['loss'],
                                             max_delta=max(float((expected[k]-actual[k]).abs().max()) for k in actual)))
    adapter = a.output/'adapter'
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    dump_json(adapter/'shared_vocabulary.json', vocabulary)
    torch.cuda.synchronize(device)
    report.update(adapter=str(adapter), adapter_sha256={
        str(p.relative_to(adapter)): sha256(p) for p in adapter.rglob('*') if p.is_file()},
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=pairs.CADENCE, required=True)
    p.add_argument('--variant', choices=pairs.VARIANTS, required=True)
    p.add_argument('--arm', choices=pairs.ARMS, required=True)
    p.add_argument('--mode', choices=('preflight', 'engineering', 'full'), required=True)
    p.add_argument('--gpu', type=int)
    p.add_argument('--engineering-run', type=Path)
    for name in ('corpus', 'verification', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('corpus-sha256', 'verification-sha256'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    cpu = a.mode == 'preflight'
    if ((cpu and (a.gpu is not None or os.environ.get('CUDA_VISIBLE_DEVICES') != '')) or
            (not cpu and (a.gpu is None or a.gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.gpu)))):
        p.error('Explicit matching CUDA visibility is required')
    if (a.mode == 'full') != (a.engineering_run is not None):
        p.error('Full training requires its passed engineering replay')
    a.corpus, a.verification, a.output = map(owned, (a.corpus, a.verification, a.output))
    torch.set_num_threads(1 if cpu else 2)
    e = Evidence()
    git = revision()
    sources = code_paths(__file__)
    hashes = {name: sha256(ROOT/name) for name in sources}
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(kind=KIND, city=a.city, variant=a.variant, task='given_route', mode=a.mode, arm=a.arm,
                  status='running', host=socket.gethostname(), gpu=a.gpu, seed=pairs.SEED, git_revision=git,
                  population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False, full_dispatch_allowed=False,
                  corpus=str(a.corpus), corpus_sha256=a.corpus_sha256, verification=str(a.verification),
                  verification_sha256=a.verification_sha256, output=str(a.output), sdpa_backend='math',
                  source_code_sha256=hashes, started_utc=datetime.now(timezone.utc).isoformat(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output/'run.json', report)
    try:
        inputs = bind_inputs(a, report, e)
        if a.mode == 'full':
            bind_engineering(a, report, e, sources)
        if not cpu:
            with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
                fit(a, report, inputs)
        e.recheck()
        if any(sha256(ROOT/name) != digest for name, digest in hashes.items()):
            raise ValueError('Pinned training source changed during the run')
        report.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        report.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        when = report.pop('_gpu_clock', None)
        report.update(elapsed_seconds=time.monotonic()-started,
                      finished_utc=datetime.now(timezone.utc).isoformat(),
                      gpu_hours=0 if when is None else (time.monotonic()-when)/3600.)
        dump_json(a.output/'run.json', report)


if __name__ == '__main__':
    main()
