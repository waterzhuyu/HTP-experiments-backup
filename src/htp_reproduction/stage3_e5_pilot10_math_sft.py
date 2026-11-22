"""Train E5 pilot10 adapters with a same-device math-SDPA replay gate."""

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

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import ROOT, dump_json, revision, sha256
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_sft_run import engineering, fit_full
from .stage2_sft_core import adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_text import TaskCollator
from .stage3_e5_pilot10_cost import cpu_slot, owned
from .stage3_e5_pilot10_sft_engineering import DATA_KEYS, INPUTS, check_preflight
from .stage3_e5_pilot10_sft_preflight import SOURCES as PREFLIGHT_SOURCES, authenticate as authenticate_sources
from .stage3_e5_pilot10_task_corpus import verify_code
from .stage3_e5_pilot10_training import LAYOUTS, code_paths, no_live_output


KIND = 'stage3_e5_pilot10_math_sft'
SOURCE_COMMAND = ['uv', 'run', '--frozen', 'python', '-m', 'htp_reproduction.stage3_e5_pilot10_sft_preflight']


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def source_arguments(pre, root):
    argv = pre['command']
    if argv[:len(SOURCE_COMMAND)] != SOURCE_COMMAND:
        raise ValueError('Expected exact E5 CPU preflight producer command')
    items = argv[len(SOURCE_COMMAND):]
    options = {}
    for flag, value in zip(items[::2], items[1::2], strict=True):
        if not flag.startswith('--') or flag[2:].replace('-', '_') in options:
            raise ValueError('Each E5 source argument must be present exactly once')
        options[flag[2:].replace('-', '_')] = value
    scope = {'city', 'layout', 'task'}
    paths = {*INPUTS, 'output'}
    if pre['task'] == 'destination':
        paths.update(('matching', 'labels'))
    if set(options) != scope | paths:
        raise ValueError('Exact own task and data paths required')
    if (any(options[k] != pre[k] for k in scope) or pre['city'] not in ('porto', 'chengdu')
            or pre['layout'] not in LAYOUTS or pre['task'] not in ('given_route', 'destination')):
        raise ValueError('Source city, layout and task must match the E5 preflight')
    for key in paths:
        options[key] = owned(Path(options[key]))
    if options.pop('output') != root or pre['output'] != str(root) or pre['experiment_id'] != root.name:
        raise ValueError('Passed E5 preflight directory must match its receipt and argv')
    return SimpleNamespace(matching=options.pop('matching', None), labels=options.pop('labels', None), **options)


def authenticate(a, record):
    """Rebuild the E5 curriculum and verify the previously sealed CPU preflight."""
    no_live_output(a.preflight)
    receipt = a.preflight/'run.json'
    evidence = Evidence()
    evidence.check(receipt, a.preflight_sha256)
    pre = json.loads(receipt.read_bytes())
    if (pre['kind'] != 'stage3_e5_pilot10_sft_cpu_preflight' or pre['status'] != 'completed'
            or pre['population_policy'] != POLICY or pre['seed'] != 42 or pre['data_fraction'] != .1
            or pre['test_dispatch_allowed'] is not False):
        raise ValueError('Only the original sealed pilot10 E5 CPU preflight may be consumed')
    options = source_arguments(pre, a.preflight)
    record.update(city=options.city, layout=options.layout, task=options.task)
    corpus, dataset, tokenizer, vocabulary, base = authenticate_sources(options, record)
    verify_code(pre, corpus.evidence, PREFLIGHT_SOURCES)
    check_preflight(pre, record, dataset)
    for name, digest in record['source_sha256'].items():
        if pre['source_sha256'].get(name) != digest:
            raise ValueError('E5 CPU preflight source chain differs')
    corpus.evidence.check(receipt, a.preflight_sha256)
    record.update(corpus=str(corpus.path), rule=corpus.record['rule'],
                  complete_epoch_samplers=pre['complete_epoch_samplers'],
                  preflight_source_verified=True)
    fields = (*DATA_KEYS, 'rule', 'corpus', 'preflight_sha256', 'complete_epoch_samplers', 'sdpa_backend')
    record['contract'] = {k: record[k] for k in fields}
    return corpus, dataset, tokenizer, vocabulary, base


def bind_engineering(a, record, evidence, sources):
    receipt = a.engineering_run/'run.json'
    evidence.check(receipt, a.engineering_sha256)
    previous = json.loads(receipt.read_bytes())
    expected = dict(kind=KIND, mode='engineering', status='completed', gpu=a.gpu,
                    contract=record['contract'], experiment_id=a.engineering_run.name,
                    output=str(a.engineering_run), optimizer_steps=2, physical_optimizer_updates=3)
    if any(previous.get(k) != v for k, v in expected.items()):
        raise ValueError('Fresh complete E5 replay for this layout, data and physical GPU required')
    probe = previous['checkpoint_replay']
    if (probe['passed'] is not True or not probe['checked_adapter_tensors']
            or probe['violating_tensors'] != 0 or probe['tolerances'] != dict(rtol=2e-4, atol=2e-6,
                                                                             loss_rtol=2e-4, loss_atol=2e-4)):
        raise ValueError('Same-arm math replay must clear the original tolerances')
    verify_code(previous, evidence, sources)
    proof = a.engineering_run/'checkpoints/update_000001/state.pt'
    evidence.check(proof, previous['engineering_checkpoint_sha256'])
    record['engineering_gate'] = dict(path=str(a.engineering_run), run_sha256=a.engineering_sha256,
                                      passed=True, fresh_initialization=True)


def replay(a, record, dataset, tokenizer, vocab, base, device):
    contract = record['contract']
    collator = TaskCollator(tokenizer.pad_token_id)
    steps = record['budget']['total_updates']
    model, record['model'] = build_model(base, vocab, device)
    optimizer, scheduler = make_optimizer(model, steps)
    checkpoint, rows, second, expected = engineering(
        model, optimizer, scheduler, dataset, collator, device, a.output, contract, record)
    record['engineering_checkpoint_sha256'] = sha256(checkpoint/'state.pt')
    dump_json(a.output/'run.json', record)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    model, _ = build_model(base, vocab, device)
    optimizer, scheduler = make_optimizer(model, steps)
    if restore_checkpoint(checkpoint, model, optimizer, scheduler, contract=contract) != dict(
            global_step=1, mode='engineering'):
        raise ValueError('Expected exact E5 engineering checkpoint boundary')
    observed = train_update(model, optimizer, scheduler, rows, collator, device)
    actual = adapter_state(model)
    if set(actual) != set(expected):
        raise ValueError('Recovered adapter tensor set changed')
    tolerances = dict(rtol=2e-4, atol=2e-6, loss_rtol=2e-4, loss_atol=2e-4)
    bad = sum(not torch.allclose(actual[k], v, rtol=tolerances['rtol'], atol=tolerances['atol'])
              for k, v in expected.items())
    loss_ok = math.isclose(observed['loss'], second['loss'], rel_tol=tolerances['loss_rtol'],
                           abs_tol=tolerances['loss_atol'])
    record['checkpoint_replay'] = dict(passed=bad == 0 and loss_ok, checked_adapter_tensors=len(expected),
        violating_tensors=bad, maximum_adapter_abs_difference=max(float((actual[k]-v).abs().max()) for k, v in expected.items()),
        continuous_loss=second['loss'], resumed_loss=observed['loss'], tolerances=tolerances)
    record.update(optimizer_steps=2, physical_optimizer_updates=3, engineering_only=True)
    if not record['checkpoint_replay']['passed']:
        raise ValueError('E5 math SDPA replay exceeded original tolerances')


def fit(a, record, dataset, tokenizer, vocab, base, device):
    contract = record['contract']
    model, record['model'] = build_model(base, vocab, device)
    optimizer, scheduler = make_optimizer(model, record['budget']['total_updates'])
    fit_full(model, optimizer, scheduler, dataset, TaskCollator(tokenizer.pad_token_id),
             device, a.output, contract, record)
    adapter = a.output/'adapter'
    model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(adapter)
    dump_json(adapter/'shared_vocabulary.json', vocab)
    record.update(adapter=str(adapter), adapter_sha256={
        str(p.relative_to(adapter)): sha256(p) for p in sorted(adapter.rglob('*')) if p.is_file()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('preflight', 'engineering', 'full'), required=True)
    for name in ('preflight', 'output', 'engineering-run'):
        p.add_argument('--'+name, required=name != 'engineering-run', type=lambda x: owned(Path(x)))
    p.add_argument('--preflight-sha256', required=True)
    p.add_argument('--engineering-sha256')
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    cpu = a.mode == 'preflight'
    full = a.mode == 'full'
    visible = '' if cpu else str(a.gpu)
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != visible or cpu != (a.gpu is None)
            or a.gpu is not None and a.gpu < 0 or full != bool(a.engineering_run)
            or full != bool(a.engineering_sha256)):
        p.error('Use exact device visibility and pass this GPU’s completed engineering receipt only for full mode')
    git = revision()
    torch.set_num_threads(1)
    started = time.monotonic()
    sources = code_paths(__file__)
    hashes = {name: sha256(ROOT/name) for name in sources}
    record = dict(kind=KIND, status='running', mode=a.mode, seed=42, population_policy=POLICY,
        data_fraction=.1, full_dispatch_allowed=False, test_dispatch_allowed=False, formal_hypothesis_result=False,
        sdpa_backend='math', preflight=str(a.preflight), preflight_sha256=a.preflight_sha256,
        started_utc=utcnow(), git_revision=git, source_code_sha256=hashes,
        gpu=a.gpu, experiment_id=a.output.name, output=str(a.output),
        command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output/'run.json', record)
    gpu_start = None
    try:
        with cpu_slot():
            corpus, dataset, tokenizer, vocab, base = authenticate(a, record)
            if full:
                bind_engineering(a, record, corpus.evidence, sources)
        record.update(training_dispatch_allowed=full, sft_release_allowed=full,
                      optimizer_steps=0, numerical_gate='Own-arms math-SDPA replay with unchanged tolerances')
        if not cpu:
            torch.set_num_threads(2)
            with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
                record['launch_idle_recheck'] = idle_unreserved(a.gpu)
                device = torch.device('cuda:0')
                torch.cuda.set_device(device)
                gpu_start = time.monotonic()
                record['device_name'] = torch.cuda.get_device_name(device)
                record['gpu_started_utc'] = utcnow()
                dump_json(a.output/'run.json', record)
                worker = fit if full else replay
                worker(a, record, dataset, tokenizer, vocab, base, device)
                torch.cuda.synchronize(device)
                record['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
                record['gpu_hours'] = (time.monotonic()-gpu_start)/3600
        verify_code(record, corpus.evidence, sources)
        corpus.evidence.recheck()
        for name, digest in record['base_model_files_sha256'].items():
            if sha256(base/name) != digest:
                raise ValueError('E5 Qwen base model changed while running')
        record.update(status='completed', source_sha256=corpus.evidence.hashes.copy())
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record.update(finished_utc=utcnow(), elapsed_seconds=time.monotonic()-started)
        record.setdefault('gpu_hours', 0 if gpu_start is None else (time.monotonic()-gpu_start)/3600)
        dump_json(a.output/'run.json', record)


if __name__ == '__main__':
    main()
