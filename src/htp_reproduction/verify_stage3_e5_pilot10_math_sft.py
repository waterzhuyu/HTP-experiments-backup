"""Independently certify a completed pilot10 E5 math-SDPA training run."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_sft_source import (
    pin_owned_files, validate_adapter_config, validate_optimizer_layout, verify_pilot10_step_stream,
)
from .stage2_sft_core import build_model
from .stage2_sft_source import finite_adapter, load_adapter_exact
from . import stage3_e5_pilot10_math_sft as train
from .stage3_e5_pilot10_cost import cpu_slot, owned
from .stage3_e5_pilot10_training import code_paths, no_live_output, verify_code
from .verify_stage2_pilot10_portable_sft import audit_checkpoints


KIND = 'stage3_e5_pilot10_math_sft_terminal'


def load_completed(path, digest):
    path = owned(path)
    no_live_output(path)
    receipt = path/'run.json'
    first = Evidence()
    first.check(receipt, digest)
    run = json.loads(receipt.read_bytes())
    expected = dict(kind=train.KIND, mode='full', status='completed', sdpa_backend='math',
                    experiment_id=path.name, output=str(path), seed=42, data_fraction=.1,
                    full_dispatch_allowed=False, test_dispatch_allowed=False, completed_epochs=2,
                    all_selected_training_completed=True, engineering_only=False,
                    optimizer_steps=run['budget']['total_updates'])
    if any(type(run.get(k)) is not type(v) or run[k] != v for k, v in expected.items()):
        raise ValueError('An own complete E5 pilot10 GPU fit is required')
    gate = run['engineering_gate']
    options = SimpleNamespace(preflight=owned(Path(run['preflight'])), preflight_sha256=run['preflight_sha256'],
                              engineering_run=owned(Path(gate['path'])), engineering_sha256=gate['run_sha256'],
                              gpu=run['gpu'])
    reconstructed = {k: run[k] for k in ('sdpa_backend', 'preflight_sha256', 'full_dispatch_allowed',
                                          'test_dispatch_allowed', 'seed', 'population_policy', 'data_fraction')}
    corpus, dataset, tokenizer, vocabulary, base = train.authenticate(options, reconstructed)
    evidence = corpus.evidence
    sources = code_paths(train.__file__)
    evidence.check(receipt, digest)
    verify_code(run, evidence, paths=sources)
    train.bind_engineering(options, reconstructed, evidence, sources)
    if run['contract'] != reconstructed['contract'] or gate != reconstructed['engineering_gate']:
        raise ValueError('Complete TRAIN/source/engineering contract differs from independent reconstruction')
    adapter_dir = path/'adapter'
    if str(adapter_dir) != run['adapter']:
        raise ValueError('Adapter path differs from the certified producer')
    pin_owned_files(evidence, adapter_dir, run['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json',
        'tokenizer.json', 'tokenizer_config.json'))
    exported = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True, trust_remote_code=False)
    if (json.loads((adapter_dir/'shared_vocabulary.json').read_bytes()) != vocabulary
            or exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or exported.special_tokens_map != tokenizer.special_tokens_map
            or any(getattr(exported, key) != getattr(tokenizer, key) for key in (
                'chat_template', 'padding_side', 'truncation_side', 'model_max_length'))):
        raise ValueError('Exported tokenizer differs from the authenticated E5 vocabulary')
    adapter = load_file(str(adapter_dir/'adapter_model.safetensors'), device='cpu')
    finite_adapter(adapter)
    steps = path/'steps.jsonl'
    evidence.check(steps)
    with steps.open() as events:
        audit = verify_pilot10_step_stream(map(json.loads, events), dataset.canonical_ids,
                                          dataset.target_tokens, run['epochs'])
    if (audit['last_step'] != run['last_step'] or audit['supervised_tokens_per_epoch'] !=
            reconstructed['training_token_accounting']['per_epoch_supervised_tokens']):
        raise ValueError('Training journal and expected canonical supervision differ')
    saved = audit_checkpoints(path, run, audit, evidence, adapter, run['contract'])
    model, layout = build_model(base, vocabulary, torch.device('cpu'))
    if layout != run['model']:
        raise ValueError('Fresh base layout differs from the original E5 fit')
    validate_adapter_config(model, adapter_dir)
    validate_optimizer_layout(saved, model, total_steps=run['budget']['total_updates'])
    del saved
    model = load_adapter_exact(model, adapter)
    audit.update(checkpoints_verified=len(audit.pop('checkpoint_progress')), optimizer_layout_verified=True,
                 final_adapter_equals_epoch2=True, canonical_train_visits=2*len(dataset),
                 adapter_tensors=len(adapter))
    evidence.recheck()
    return model, exported, run, evidence, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sft-run', type=lambda x: owned(Path(x)), required=True)
    p.add_argument('--sft-sha256', required=True)
    p.add_argument('--output', type=lambda x: owned(Path(x)), required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Terminal audit is CPU-only')
    torch.set_num_threads(1)
    git = revision()
    hashes = {name: sha256(ROOT/name) for name in code_paths(__file__)}
    record = dict(kind=KIND, status='running', seed=42, device='cpu', gpu_hours=0,
                  test_dispatch_allowed=False, git_revision=git, source_code_sha256=hashes,
                  sft_run=str(a.sft_run), source_run_sha256=a.sft_sha256, started_utc=train.utcnow(),
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    a.output.touch(exist_ok=False)
    dump_json(a.output, record)
    try:
        with cpu_slot():
            model, tokenizer, run, evidence, audit = load_completed(a.sft_run, a.sft_sha256)
        ids = tokenizer.encode('Trajectory:', add_special_tokens=False)
        ids += tokenizer.convert_tokens_to_ids(['<road_0>', '<a_0>', '<b_0>', '<dur_0>'])
        tensor = torch.tensor([ids])
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(input_ids=tensor, attention_mask=torch.ones_like(tensor), use_cache=True, return_dict=True)
        if (result.logits.shape != (1, len(ids), len(tokenizer)) or not torch.isfinite(result.logits).all()
                or result.past_key_values is None or result.past_key_values.get_seq_length() != len(ids)
                or model.training or any(p.requires_grad for p in model.parameters())):
            raise ValueError('Frozen E5 adapter failed the synthetic CPU cache probe')
        verify_code(record, evidence, paths=code_paths(__file__))
        evidence.recheck()
        record.update(status='passed', city=run['city'], layout=run['layout'], task=run['task'],
                      source_git_revision=run['git_revision'], adapter=run['adapter'],
                      training_audit=audit, input_contract=run['contract'],
                      synthetic_probe=dict(tokens=len(ids), finite_logits=True, no_real_trip_or_target_input=True),
                      source_sha256=evidence.hashes.copy())
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['finished_utc'] = train.utcnow()
        dump_json(a.output, record)


if __name__ == '__main__':
    main()
