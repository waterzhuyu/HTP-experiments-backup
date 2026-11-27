"""Fit matched Qwen given-route adapters for E-quant corpora."""

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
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
from .stage2_pilot10_portable_evaluate import required
from .stage2_pilot10_portable_sft_run import PortableTrainDataset, preflight
from .stage2_pilot10_sft_source import pin_owned_files
from .stage2_pilot10_sft_run import BASE_MODEL, engineering, fit_full, update_budget
from .stage2_sft_core import CONFIG, adapter_state, build_model, make_optimizer, restore_checkpoint, train_update
from .stage2_text import TaskCollator, shared_special_tokens
from .stage3_e2_pilot10_route_sft import bind_base, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_equant_pilot10_corpus import KIND as CORPUS_KIND, __file__ as corpus_entry
from .stage3_equant_pilot10_train import CODE_COUNT, METHODS


KIND = 'stage3_equant_pilot10_given_route_sft'
CONTRACT_KEYS = ('city', 'variant', 'quantizer', 'corpus_sha256', 'control_corpus_sha256', 'budget',
                 'shared_vocabulary_sha256', 'training_config', 'base_model_files_sha256', 'data_order')


# The old corpus only imports these reconstruction functions. The two versions
# differ in the standalone reconstruction CLI's CPU lock and receipt.
RECONSTRUCTION_SOURCE = 'src/htp_reproduction/stage3_e5_pilot10_reconstruction.py'
CORPUS_RECONSTRUCTION_SHA256 = '1914d13fdd7205f831b2d719655a8a7b3cd2e1acd08be17053b3c4ba9865289a'
CURRENT_RECONSTRUCTION_SHA256 = '0755ac6f4aa84a916aed9a3eaf1da291609937a750aa076a1894de3424a78621'


def verify_corpus_code(record, evidence):
    paths = code_paths(corpus_entry)
    hashes = record['source_code_sha256']
    source = ROOT / RECONSTRUCTION_SOURCE
    if (RECONSTRUCTION_SOURCE not in paths
            or hashes.get(RECONSTRUCTION_SOURCE) != CORPUS_RECONSTRUCTION_SHA256
            or sha256(source) != CURRENT_RECONSTRUCTION_SHA256):
        return verify_code(record, evidence, paths=paths)

    if set(hashes) != set(paths):
        raise ValueError('Complete source inventory required')
    revision = record['git_revision']
    archived = subprocess.check_output(['git', 'show', f'{revision}:{RECONSTRUCTION_SOURCE}'], cwd=ROOT)
    if hashlib.sha256(archived).hexdigest() != CORPUS_RECONSTRUCTION_SHA256:
        raise ValueError('E-quant reconstruction dependency differs from the corpus producer Git')
    remaining = {name: checksum for name, checksum in hashes.items() if name != RECONSTRUCTION_SOURCE}
    verify_code({**record, 'source_code_sha256': remaining}, evidence,
                paths=[name for name in paths if name != RECONSTRUCTION_SOURCE])
    evidence.check(source, CURRENT_RECONSTRUCTION_SHA256)

def bound_corpus(path, digest, evidence):
    manifest = path / 'run.json'
    evidence.check(manifest, digest)
    r = json.loads(manifest.read_bytes())
    required(r, dict(kind=CORPUS_KIND, status='completed', seed=42, data_fraction=.1,
                     population_policy=POLICY, task='given_route', base_model=str(BASE_MODEL),
                     test_dispatch_allowed=False))
    verify_corpus_code(r, evidence)
    pin_owned_files(evidence, path, {**r['output_sha256'], 'run.json': digest},
                    required=('tokenizer/tokenizer.json', 'shared_vocabulary.json'))
    return r


def data_inputs(a, r, evidence):
    own = bound_corpus(a.corpus, a.corpus_sha256, evidence)
    control = own if own['quantizer'] == 'rq' else bound_corpus(a.control_corpus, a.control_corpus_sha256, evidence)
    if own['quantizer'] not in ('rq', *METHODS) or control['quantizer'] != 'rq':
        raise ValueError('Own quantizer input and matched RQ control required')
    fields = ('city', 'variant', 'counts', 'num_roads', 'original_task_run_sha256', 'population_manifest',
              'context_capacity', 'vocabulary_size')
    if any(own[k] != control[k] for k in fields):
        raise ValueError('Quantizer arms use different populations, layouts or starting vocabulary')
    for split in ('train', 'validation'):
        if own['splits'][split]['public_prefix_sha256'] != control['splits'][split]['public_prefix_sha256']:
            raise ValueError('Actual public prompt IDs differ')
    vname = 'shared_vocabulary.json'
    if own['output_sha256'][vname] != control['output_sha256'][vname]:
        raise ValueError('Quantizer SFT shares the full extended token inventory')
    for name, digest in own['output_sha256'].items():
        if name.startswith('tokenizer/') and control['output_sha256'].get(name) != digest:
            raise ValueError('Quantizer tokenizer files must exactly match the RQ control')
    vocabulary = json.loads((a.corpus / vname).read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(a.corpus / 'tokenizer', local_files_only=True, trust_remote_code=False)
    expected = shared_special_tokens(own['num_roads']) + [f'<q_{i}>' for i in range(CODE_COUNT)]
    if (vocabulary['added_tokens'] != expected or tokenizer.convert_tokens_to_ids(expected) != vocabulary['added_ids']
            or len(tokenizer) != own['vocabulary_size'] or len(tokenizer) != vocabulary['vocabulary_size'] or tokenizer.pad_token_id != tokenizer.eos_token_id):
        raise ValueError('Actual shared source and code vocabularies changed')
    manifest = owned(own['population_manifest'])
    ids = manifest / 'train_traj_ids.npy'
    evidence.check(ids, own['source_sha256'][str(ids)])
    canonical = np.load(ids, allow_pickle=False)
    if len(canonical) != own['counts']['train'] or not np.all(np.diff(canonical) > 0):
        raise ValueError('Complete canonical TRAIN row order required')
    corpus = SimpleNamespace(record=own, evidence=evidence)
    dataset = PortableTrainDataset(corpus, canonical)
    r.update(city=own['city'], variant=own['variant'], quantizer=own['quantizer'],
             control_corpus_sha256=a.corpus_sha256 if own is control else a.control_corpus_sha256,
             budget=update_budget(len(dataset)), data_order=dataset.order_evidence,
             shared_vocabulary_sha256=own['output_sha256'][vname],
             training_config=CONFIG.copy(), base_model_files_sha256=bind_base(evidence),
             per_epoch_target_tokens=int(dataset.target_tokens.sum()),
             per_epoch_unpadded_context_tokens=int((dataset.target_tokens + dataset.prefix_tokens).sum()),
             vocabulary=dict(vocabulary_size=len(tokenizer), added_token_count=len(expected)))
    preflight(a, r, corpus, dataset, tokenizer)
    return dataset, tokenizer, vocabulary


def fit(a, r, evidence, dataset, tokenizer, vocab):
    contract = {key: r[key] for key in CONTRACT_KEYS}
    if a.mode == 'full':
        eng = owned(a.engineering_run) / 'run.json'
        receipt = evidence.record(eng)
        required(receipt, dict(kind=KIND, mode='engineering', status='completed', gpu=a.gpu, **contract))
        if receipt['checkpoint_replay']['passed'] is not True:
            raise ValueError('Own-arm reload replay required')
        verify_code(receipt, evidence, paths=code_paths(__file__))
        r['engineering_run_sha256'] = evidence.hashes[str(eng)]
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        r['_gpu_started'] = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        model, r['model'] = build_model(BASE_MODEL, vocab, device)
        steps = r['budget']['total_updates']
        optimizer, scheduler = make_optimizer(model, steps)
        collator = TaskCollator(tokenizer.pad_token_id)
        if a.mode == 'full':
            fit_full(model, optimizer, scheduler, dataset, collator, device, a.output, contract, r)
        else:
            checkpoint, rows, expected_loss, expected = engineering(model, optimizer, scheduler, dataset,
                collator, device, a.output, contract, r)
            del model, optimizer, scheduler
            gc.collect()
            torch.cuda.empty_cache()
            model, _ = build_model(BASE_MODEL, vocab, device)
            optimizer, scheduler = make_optimizer(model, steps)
            if restore_checkpoint(checkpoint, model, optimizer, scheduler, contract=contract) != dict(
                    global_step=1, mode='engineering'):
                raise ValueError('Wrong checkpoint boundary')
            observed = train_update(model, optimizer, scheduler, rows, collator, device)
            actual = adapter_state(model)
            if actual.keys() != expected.keys():
                raise ValueError('Reloaded trainable state differs')
            bad = sum(not torch.allclose(v, actual[k], rtol=2e-4, atol=2e-6) for k, v in expected.items())
            loss_ok = math.isclose(observed['loss'], expected_loss['loss'], rel_tol=2e-4, abs_tol=2e-4)
            r['checkpoint_replay'] = dict(passed=not bad and loss_ok, differing_tensors=bad,
                                          checked_tensors=len(expected), observed_loss=observed['loss'],
                                          expected_loss=expected_loss['loss'])
            if not r['checkpoint_replay']['passed']:
                raise ValueError('Quantizer arm reload diverged')
            r.update(optimizer_steps=2, physical_optimizer_updates=3, engineering_only=True)
        adapter = a.output / 'adapter'
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(adapter)
        dump_json(adapter / 'vocabulary.json', vocab)
        r.update(adapter=str(adapter), adapter_sha256={str(p.relative_to(adapter)): sha256(p)
                  for p in adapter.rglob('*') if p.is_file()},
                 peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('preflight', 'engineering', 'full'), required=True)
    for name in ('corpus', 'output', 'control-corpus', 'engineering-run'):
        p.add_argument('--'+name, required=name in ('corpus', 'output'), type=owned)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--control-corpus-sha256')
    p.add_argument('--gpu', type=int)
    a = p.parse_args()
    cpu = a.mode == 'preflight'
    if (cpu != (a.gpu is None) or os.environ.get('CUDA_VISIBLE_DEVICES') != ('' if cpu else str(a.gpu))
            or (a.engineering_run is not None) != (a.mode == 'full')
            or bool(a.control_corpus) != bool(a.control_corpus_sha256)):
        p.error('Use exact CUDA visibility and the requested immutable corpus and engineering receipts')
    torch.set_num_threads(1 if cpu else 2)
    paths = code_paths(__file__)
    code = {path: sha256(ROOT / path) for path in paths}
    a.output.mkdir(parents=True, exist_ok=False)
    evidence = Evidence()
    r = dict(kind=KIND, status='running', mode=a.mode, seed=42, data_fraction=.1, sdpa_backend='math',
             gpu=a.gpu, output=str(a.output), population_policy=POLICY, test_dispatch_allowed=False,
             corpus=str(a.corpus), corpus_sha256=a.corpus_sha256,
             control_corpus=None if a.control_corpus is None else str(a.control_corpus),
             engineering_run=None if a.engineering_run is None else str(a.engineering_run),
             source_code_sha256=code, git_revision=revision(), started_utc=utcnow(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output / 'run.json', r)
    try:
        evidence.check(a.corpus / 'run.json', a.corpus_sha256)
        ref = json.loads((a.corpus / 'run.json').read_bytes())
        if (ref['quantizer'] == 'rq') == bool(a.control_corpus):
            raise ValueError('Only candidates need a separate RQ control corpus')
        dataset, tokenizer, vocab = data_inputs(a, r, evidence)
        if not cpu:
            fit(a, r, evidence, dataset, tokenizer, vocab)
        evidence.recheck()
        if any(sha256(ROOT / path) != digest for path, digest in code.items()):
            raise ValueError('Quantizer SFT source changed')
        r.update(status='completed', source_sha256=evidence.hashes)
    except BaseException as error:
        r.update(status='failed', error=repr(error))
        raise
    finally:
        start = r.pop('_gpu_started', None)
        r.update(finished_utc=utcnow(), gpu_hours=(time.monotonic()-start)/3600 if start is not None else 0)
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
