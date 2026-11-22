"""Independently audit a complete matched E-quant Qwen adapter."""

import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_portable_evaluate import required
from .stage2_pilot10_sft_source import validate_adapter_config, validate_optimizer_layout, verify_pilot10_step_stream
from .stage2_sft_source import load_adapter_exact
from .stage3_e5_pilot10_training import code_paths, verify_code
from . import stage3_equant_pilot10_sft as train
from .stage3_e2_pilot10_route_sft import utcnow
from .verify_stage3_e2_pilot10_route_sft import check_checkpoints, load_final_adapter, restore_model


KIND = 'stage3_equant_pilot10_given_route_sft_terminal'


def check_run(path, digest, evidence):
    path = owned(path)
    meta = path / 'run.json'
    evidence.check(meta, digest)
    r = json.loads(meta.read_bytes())
    required(r, dict(kind=train.KIND, status='completed', mode='full', seed=42, data_fraction=.1,
                     output=str(path), population_policy=POLICY, test_dispatch_allowed=False,
                     completed_epochs=2, all_selected_training_completed=True, engineering_only=False,
                     sdpa_backend='math', optimizer_steps=r['budget']['total_updates']))
    verify_code(r, evidence, paths=code_paths(train.__file__))
    return r


def verify(a, evidence, record):
    path = a.sft_run
    r = check_run(path, a.sft_sha256, evidence)
    control = owned(r['control_corpus']) if r['control_corpus'] is not None else None
    opts = SimpleNamespace(corpus=owned(r['corpus']), corpus_sha256=r['corpus_sha256'],
                           control_corpus=control, control_corpus_sha256=r['control_corpus_sha256'])
    rebuilt = dict(corpus_sha256=r['corpus_sha256'])
    dataset, tokenizer, vocab = train.data_inputs(opts, rebuilt, evidence)
    binding = {key: r[key] for key in train.CONTRACT_KEYS}
    required(rebuilt, {**binding, 'complete_epoch_samplers': r['complete_epoch_samplers'],
                       'per_epoch_target_tokens': r['per_epoch_target_tokens']})
    eng = owned(r['engineering_run']) / 'run.json'
    evidence.check(eng, r['engineering_run_sha256'])
    engineering = json.loads(eng.read_bytes())
    required(engineering, dict(kind=train.KIND, status='completed', mode='engineering', gpu=r['gpu'], **binding))
    if engineering['checkpoint_replay']['passed'] is not True:
        raise ValueError('Full SFT did not bind its own passed replay')
    verify_code(engineering, evidence, paths=code_paths(train.__file__))
    evidence.check(path / 'steps.jsonl')
    with (path / 'steps.jsonl').open() as f:
        audit = verify_pilot10_step_stream(map(json.loads, f), dataset.canonical_ids,
                                         dataset.target_tokens, r['epochs'])
    if (audit['last_step'] != r['last_step']
            or audit['supervised_tokens_per_epoch'] != r['per_epoch_target_tokens']):
        raise ValueError('Actual quantizer stream differs from certified targets')
    adapter, exported, exported_vocab = load_final_adapter(path, r, evidence)
    if (exported_vocab != vocab or exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or exported.special_tokens_map != tokenizer.special_tokens_map):
        raise ValueError('Exact frozen Qwen tokenizer and shared vocabulary required')
    state = check_checkpoints(path, r, audit, evidence, adapter, binding=binding)
    model = restore_model(r, vocab)
    validate_adapter_config(model, path / 'adapter')
    validate_optimizer_layout(state, model, total_steps=r['budget']['total_updates'])
    del state
    model = load_adapter_exact(model, adapter)
    ids = tokenizer.encode('Trajectory:', add_special_tokens=False) + vocab['single_codebook_token_ids'][:2]
    tensor = torch.tensor([ids])
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=True, return_dict=True)
    if (tuple(result.logits.shape) != (1, len(ids), len(tokenizer))
            or not torch.isfinite(result.logits).all() or result.past_key_values.get_seq_length() != len(ids)):
        raise ValueError('Independent synthetic CPU decode cache probe failed')
    audit['checkpoints_verified'] = len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True, final_adapter_equals_epoch2=True,
                 canonical_train_visits=2 * len(dataset))
    record.update(city=r['city'], variant=r['variant'], quantizer=r['quantizer'],
                  corpus=r['corpus'], corpus_sha256=r['corpus_sha256'],
                  source_git_revision=r['git_revision'], training_audit=audit,
                  synthetic_cache_probe=dict(finite_logits=True, tokens=len(ids), no_real_trip_input=True))
    evidence.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sft-run', type=owned, required=True)
    p.add_argument('--sft-sha256', required=True)
    p.add_argument('--output', type=owned, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Terminal audit is CPU only')
    torch.set_num_threads(1)
    evidence = Evidence()
    paths = code_paths(__file__)
    code = {path: sha256(ROOT / path) for path in paths}
    record = dict(kind=KIND, status='running', seed=42, gpu_hours=0, test_dispatch_allowed=False,
                  sft_run=str(a.sft_run), source_run_sha256=a.sft_sha256, git_revision=revision(),
                  source_code_sha256=code, started_utc=utcnow(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.touch(exist_ok=False)
    dump_json(a.output, record)
    try:
        verify(a, evidence, record)
        if any(sha256(ROOT / path) != checksum for path, checksum in code.items()):
            raise ValueError('Quantizer verification source changed')
        record.update(status='passed', source_sha256=evidence.hashes)
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        record['finished_utc'] = utcnow()
        dump_json(a.output, record)


if __name__ == '__main__':
    main()
