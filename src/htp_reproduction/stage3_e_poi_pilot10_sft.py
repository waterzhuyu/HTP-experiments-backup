"""Fit either verified Porto POI arm with the fixed shared Qwen LoRA recipe."""
import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_sft_run import PortableTrainDataset, preflight
from .stage2_pilot10_sft_run import BASE_MODEL, engineering, fit_full
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_sft_run import index_digest, update_budget
from .stage2_text import TaskCollator, shared_special_tokens
from .stage3_e2_pilot10_route_sft import bind_base
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_poi_pilot10_pairs import ARMS, KIND as CORPUS_KIND, TASKS, added_symbols
from .verify_stage3_e_poi_pilot10_pairs import KIND as VERIFY_KIND


KIND = 'stage3_porto_e_poi_pilot10_sft'
VERIFY_ENTRY = ROOT / 'src/htp_reproduction/verify_stage3_e_poi_pilot10_pairs.py'


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def source_file(path, root, digests, e):
    path = Path(path).resolve()
    digest = digests[str(path.relative_to(root))]
    e.check(path, digest)
    return path, digest


def inputs(a, e, r):
    e.check(a.corpus/'run.json', a.corpus_sha256)
    c = e.record(a.corpus/'run.json')
    expect = dict(kind=CORPUS_KIND, status='completed', city='porto', variant='E3-c', seed=42,
                  population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False)
    if any(c.get(k) != v for k, v in expect.items()):
        raise ValueError('Completed fixed Porto POI corpus required')
    e.check(a.verification, a.verification_sha256)
    v = e.record(a.verification)
    if any(v.get(k) != x for k, x in dict(kind=VERIFY_KIND, status='passed', checked_corpus=str(a.corpus),
           checked_run_sha256=a.corpus_sha256, seed=42, test_dispatch_allowed=False).items()):
        raise ValueError('Exact independent paired feature replay required')
    verify_code(v, e, paths=code_paths(VERIFY_ENTRY))
    all_rows = c['results'][a.task]['train']
    summary = all_rows['summary']
    totals = v['checked'][a.task+'/train']
    refs = all_rows['arms'][a.arm]['shards']
    ids = []
    for f in refs:
        path, digest = source_file(f['path'], a.corpus, c['output_sha256'], e)
        if digest != f['sha256'] or digest != v['source_sha256'][str(path)]:
            raise ValueError('TRAIN shard is outside the verified POI cohort')
        ids.append(pq.read_table(path, columns=['traj_id'])['traj_id'].to_numpy())
    ids = np.concatenate(ids).astype(np.int64, copy=False)
    if (len(ids) != summary['eligible'] or np.any(np.diff(ids) <= 0) or totals['rows'] != summary['requested']
            or totals['target_tokens'] != summary['per_arm_total_supervised_tokens']):
        raise ValueError('Canonical eligible TRAIN IDs or paired budget differ')
    corpus = SimpleNamespace(record={'splits': {'train': {'shards': refs}}}, evidence=e)
    dataset = PortableTrainDataset(corpus, ids)
    n_target = int(dataset.target_tokens.sum())
    if n_target != totals['target_tokens'] or (a.task == 'next_road' and np.any(dataset.target_tokens != 2)):
        raise ValueError('Actual TRAIN answer-token accounting differs')
    for path in c['output_sha256']:
        if path.startswith('tokenizer/') or path == 'shared_vocabulary.json':
            source_file(a.corpus/path, a.corpus, c['output_sha256'], e)
    tokenizer = AutoTokenizer.from_pretrained(a.corpus/'tokenizer', local_files_only=True, trust_remote_code=False)
    vocabulary = e.record(a.corpus/'shared_vocabulary.json')
    symbols = shared_special_tokens(c['num_roads']) + added_symbols()
    if (vocabulary['added_tokens'] != symbols or vocabulary['added_ids'] != tokenizer.convert_tokens_to_ids(symbols)
            or len(tokenizer) != vocabulary['vocabulary_size'] or tokenizer.eos_token_id != 151645):
        raise ValueError('Common original E3-c plus exact newly registered POI symbols required')
    r.update(config=CONFIG.copy(), budget=update_budget(len(dataset)),
             eligible_train_ids_sha256=index_digest(ids), data_order=dataset.order_evidence,
             paired_layout_and_answer_sha256=summary['paired_layout_and_answer_sha256'],
             per_epoch_target_tokens=n_target,
             per_epoch_context_tokens=int((dataset.prefix_tokens+dataset.target_tokens).sum()),
             source_corpus_git=c['git_revision'], base_model_files_sha256=bind_base(e),
             vocabulary_size=len(tokenizer), eligible_train_rows=len(dataset),
             requested_train_rows=int(summary['requested']),
             requested_validation_rows=c['results'][a.task]['validation']['summary']['requested'])
    preflight(a, r, corpus, dataset, tokenizer)
    return dataset, tokenizer, vocabulary


def contract(r):
    fields = ('task', 'arm', 'corpus_sha256', 'verification_sha256', 'source_corpus_git', 'config', 'budget',
              'eligible_train_ids_sha256', 'paired_layout_and_answer_sha256', 'per_epoch_target_tokens',
              'per_epoch_context_tokens', 'base_model_files_sha256')
    return {k: r[k] for k in fields}


def train(a, r, e, dataset, tokenizer, vocabulary):
    binding = contract(r)
    if a.mode == 'full':
        path = owned(a.engineering_run)
        tested = e.record(path/'run.json')
        if (tested.get('kind') != KIND or tested.get('mode') != 'engineering' or tested.get('status') != 'completed'
                or tested.get('checkpoint_replay', {}).get('passed') is not True or tested.get('gpu') != a.gpu
                or contract(tested) != binding):
            raise ValueError('Independent passed engineering replay on the same card required')
        verify_code(tested, e, paths=code_paths(__file__))
        r['engineering_run_sha256'] = e.hashes[str(path/'run.json')]
    r['launch_idle_recheck'] = idle_unreserved(a.gpu)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    r['_gpu_clock'] = time.monotonic()
    r.update(gpu_started_utc=utcnow(), device_name=torch.cuda.get_device_name(device))
    dump_json(a.output/'run.json', r)
    model, r['model'] = build_model(BASE_MODEL, vocabulary, device)
    optimizer, scheduler = make_optimizer(model, r['budget']['total_updates'])
    collator = TaskCollator(tokenizer.pad_token_id)
    if a.mode == 'full':
        fit_full(model, optimizer, scheduler, dataset, collator, device, a.output, binding, r)
    else:
        checkpoint, rows, second, expected = engineering(model, optimizer, scheduler, dataset, collator, device,
                                                          a.output, binding, r)
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        model, _ = build_model(BASE_MODEL, vocabulary, device)
        optimizer, scheduler = make_optimizer(model, r['budget']['total_updates'])
        progress = restore_checkpoint(checkpoint, model, optimizer, scheduler, contract=binding)
        if progress != dict(global_step=1, mode='engineering'):
            raise ValueError('Unexpected POI replay checkpoint progress')
        replay = train_update(model, optimizer, scheduler, rows, collator, device)
        actual = adapter_state(model)
        if set(actual) != set(expected):
            raise ValueError('POI checkpoint replay parameter names changed')
        fails = sum(not torch.allclose(expected[k], actual[k], rtol=2e-4, atol=2e-6) for k in actual)
        delta = max(float((actual[k]-expected[k]).abs().max()) for k in actual)
        passed = fails == 0 and math.isclose(replay['loss'], second['loss'], rel_tol=2e-4, abs_tol=2e-4)
        r.update(optimizer_steps=2, physical_optimizer_updates=3, engineering_only=True,
                 checkpoint_replay=dict(passed=passed, checked_tensors=len(expected), differing_tensors=fails,
                                        max_absolute_error=delta, expected_loss=second['loss'], observed_loss=replay['loss']))
        if not passed:
            raise ValueError('POI exact adapted training checkpoint did not replay within tolerance')
    adapter = a.output/'adapter'
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    dump_json(adapter/'shared_vocabulary.json', vocabulary)
    r.update(adapter=str(adapter), adapter_sha256={str(p.relative_to(adapter)): sha256(p)
              for p in adapter.rglob('*') if p.is_file()},
             peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus', 'verification', 'output', 'engineering-run'):
        p.add_argument('--'+key, type=Path, required=key != 'engineering-run')
    for name in ('corpus-sha256', 'verification-sha256'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--mode', choices=('preflight','engineering','full'), required=True)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    cpu = a.mode == 'preflight'
    if cpu != (a.gpu is None) or os.environ.get('CUDA_VISIBLE_DEVICES') != ('' if cpu else str(a.gpu)):
        p.error('Explicit CUDA visibility required')
    if (a.mode == 'full') != (a.engineering_run is not None):
        p.error('Full mode alone requires a matching engineering receipt')
    a.corpus, a.verification, a.output = map(owned, (a.corpus, a.verification, a.output))
    torch.set_num_threads(1 if cpu else 2)
    e = Evidence()
    git = revision()
    source = {k:sha256(ROOT/k) for k in code_paths(__file__)}
    a.output.mkdir(parents=True, exist_ok=False)
    r = dict(kind=KIND, status='running', mode=a.mode, task=a.task, arm=a.arm, city='porto', variant='E3-c',
             seed=42, git_revision=git, gpu=a.gpu, population_policy=POLICY, data_fraction=.1,
             test_dispatch_allowed=False, corpus=str(a.corpus), corpus_sha256=a.corpus_sha256,
             verification=str(a.verification), verification_sha256=a.verification_sha256,
             output=str(a.output), sdpa_backend='math', started_utc=utcnow(), source_code_sha256=source,
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output/'run.json', r)
    try:
        dataset, tokenizer, vocabulary = inputs(a, e, r)
        if not cpu:
            with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
                train(a, r, e, dataset, tokenizer, vocabulary)
        e.recheck()
        if any(sha256(ROOT/p) != h for p,h in source.items()):
            raise ValueError('POI training source changed during the run')
        r.update(status='completed', source_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        clock = r.pop('_gpu_clock', None)
        r.update(finished_utc=utcnow(), gpu_hours=0 if clock is None else (time.monotonic()-clock)/3600.)
        dump_json(a.output/'run.json', r)


if __name__=='__main__':
    main()
