"""Verify a completed Porto POI model, its exact TRAIN stream and saved adapter."""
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
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import (
    pin_owned_files, validate_adapter_config, validate_optimizer_layout, verify_pilot10_step_stream,
)
from .stage2_sft_source import load_adapter_exact
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_poi_pilot10_pairs import ARMS, TASKS
from .stage3_e_poi_pilot10_sft import KIND as TRAIN_KIND, contract, inputs, utcnow
from .verify_stage3_e2_pilot10_route_sft import check_checkpoints, restore_model


KIND = 'stage3_porto_e_poi_pilot10_sft_terminal'
TRAIN_ENTRY = ROOT / 'src/htp_reproduction/stage3_e_poi_pilot10_sft.py'


def trained_run(folder, digest, e):
    e.check(folder / 'run.json', digest)
    r = e.record(folder / 'run.json')
    expect = dict(kind=TRAIN_KIND, status='completed', mode='full', output=str(folder), city='porto',
                  variant='E3-c', seed=42, population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False,
                  completed_epochs=2, all_selected_training_completed=True, engineering_only=False, sdpa_backend='math')
    if (any(r.get(k) != v for k, v in expect.items()) or r.get('task') not in TASKS or r.get('arm') not in ARMS
            or r['optimizer_steps'] != r['budget']['total_updates']):
        raise ValueError('Exact own completed two-epoch Porto POI training required')
    verify_code(r, e, paths=code_paths(TRAIN_ENTRY))
    return r


def adapter_assets(folder, r, e):
    path = folder / 'adapter'
    if r['adapter'] != str(path):
        raise ValueError('Expected complete arm-owned adapter')
    pin_owned_files(e, path, r['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json',
        'tokenizer.json', 'tokenizer_config.json',
    ))
    weights = load_file(str(path / 'adapter_model.safetensors'), device='cpu')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    vocab = e.record(path / 'shared_vocabulary.json')
    if (len(tokenizer) != r['vocabulary_size'] or len(tokenizer) != vocab['vocabulary_size']
            or tokenizer.convert_tokens_to_ids(vocab['added_tokens']) != vocab['added_ids']
            or tokenizer.eos_token_id != 151645):
        raise ValueError('Final Porto tokenizer differs from trained vocabulary')
    return weights, tokenizer, vocab


def verify(a, e):
    r = trained_run(a.sft_run, a.sft_sha256, e)
    args = SimpleNamespace(corpus=owned(Path(r['corpus'])), corpus_sha256=r['corpus_sha256'],
                           verification=owned(Path(r['verification'])), verification_sha256=r['verification_sha256'],
                           task=r['task'], arm=r['arm'])
    expected = dict(task=args.task, arm=args.arm, corpus_sha256=args.corpus_sha256,
                    verification_sha256=args.verification_sha256)
    dataset, original, vocabulary = inputs(args, e, expected)
    if (contract(r) != contract(expected) or r['data_order'] != expected['data_order']
            or r['complete_epoch_samplers'] != expected['complete_epoch_samplers']):
        raise ValueError('Training contract differs from independently verified rows')
    engineering = a.engineering_run / 'run.json'
    e.check(engineering, r['engineering_run_sha256'])
    eng = e.record(engineering)
    if (eng.get('kind') != TRAIN_KIND or eng.get('mode') != 'engineering' or eng.get('status') != 'completed'
            or eng.get('checkpoint_replay', {}).get('passed') is not True or eng['gpu'] != r['gpu']
            or contract(eng) != contract(r) or eng['output'] != str(a.engineering_run)):
        raise ValueError('Own completed same-card engineering replay required')
    verify_code(eng, e, paths=code_paths(TRAIN_ENTRY))
    weights, tokenizer, exported = adapter_assets(a.sft_run, r, e)
    if (exported != vocabulary or tokenizer.backend_tokenizer.to_str() != original.backend_tokenizer.to_str()
            or tokenizer.special_tokens_map != original.special_tokens_map):
        raise ValueError('Exported tokenizer is incompatible with the paired corpus')
    stream = a.sft_run / 'steps.jsonl'
    e.check(stream)
    with stream.open() as f:
        audit = verify_pilot10_step_stream(map(json.loads, f), dataset.canonical_ids, dataset.target_tokens, r['epochs'])
    if audit['last_step'] != r['last_step'] or audit['supervised_tokens_per_epoch'] != r['per_epoch_target_tokens']:
        raise ValueError('SFT journal differs from fixed target ledger')
    state = check_checkpoints(a.sft_run, r, audit, e, weights, binding=contract(r))
    model = restore_model(r, vocabulary)
    validate_adapter_config(model, a.sft_run / 'adapter')
    validate_optimizer_layout(state, model, total_steps=r['budget']['total_updates'])
    del state
    model = load_adapter_exact(model, weights)
    ids = tokenizer.encode('POI:', add_special_tokens=False) + vocabulary['poi_ids'][:3]
    probe = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        output = model(input_ids=probe, attention_mask=torch.ones_like(probe), use_cache=True, return_dict=True)
    if (tuple(output.logits.shape) != (1, len(ids), len(tokenizer)) or not torch.isfinite(output.logits).all()
            or output.past_key_values.get_seq_length() != len(ids)):
        raise ValueError('Verified saved Porto model failed cached synthetic-text forward')
    audit['checkpoints_verified'] = len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True, final_adapter_equals_epoch2=True, adapter_tensors=len(weights),
                 canonical_train_visits=2*len(dataset))
    e.recheck()
    return dict(task=r['task'], arm=r['arm'], source_git_revision=r['git_revision'], corpus=r['corpus'],
                corpus_sha256=r['corpus_sha256'], training_audit=audit,
                synthetic_cache_probe=dict(finite_logits=True, input_tokens=len(ids)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('sft-run', 'engineering-run', 'output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--sft-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Porto adapter terminal requires CPU only')
    a.sft_run, a.engineering_run, a.output = map(owned, (a.sft_run, a.engineering_run, a.output))
    torch.set_num_threads(1)
    git = revision()
    hashes = {n: sha256(ROOT/n) for n in code_paths(__file__)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        f.write('{}\n')
    e = Evidence()
    r = dict(kind=KIND, status='running', git_revision=git, source_run_sha256=a.sft_sha256,
             sft_run=str(a.sft_run), gpu_hours=0, seed=42, test_dispatch_allowed=False,
             source_code_sha256=hashes, started_utc=utcnow(),
             command=['uv','run','--frozen','python','-m',__spec__.name,*sys.argv[1:]])
    dump_json(a.output, r)
    try:
        r.update(verify(a, e))
        if any(sha256(ROOT/n) != h for n,h in hashes.items()):
            raise ValueError('Porto terminal verifier code changed')
        r.update(status='passed', artifact_sha256=e.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = utcnow()
        dump_json(a.output, r)


if __name__=='__main__':
    main()
