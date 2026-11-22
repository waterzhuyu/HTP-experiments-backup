"""Verify an E-style SFT arm's whole TRAIN stream, checkpoints and exact adapter."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage234_pilot10 import POLICY
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import validate_adapter_config, validate_optimizer_layout, verify_pilot10_step_stream
from .stage2_pilot10_task_corpus import verify_code
from .stage2_sft_source import load_adapter_exact
from . import stage3_e_style_pilot10_pairs as pairs
from . import stage3_e_style_pilot10_sft as sft
from .stage3_e5_pilot10_training import code_paths
from .verify_stage3_e2_pilot10_route_sft import check_checkpoints, restore_model
from .verify_stage3_e_poi_pilot10_sft import adapter_assets

KIND = 'stage3_e_style_pilot10_sft_terminal'


def verify(a, e):
    r = pairs.checked_record(a.sft_run/'run.json', a.sft_sha256, e)
    pairs.require(r, dict(kind=sft.KIND, status='completed', mode='full', output=str(a.sft_run),
                          seed=pairs.SEED, population_policy=POLICY, data_fraction=.1, task='given_route',
                          test_dispatch_allowed=False, full_dispatch_allowed=False, completed_epochs=2,
                          all_selected_training_completed=True, engineering_only=False, sdpa_backend='math'))
    if (r['city'] not in pairs.CADENCE or r['variant'] not in pairs.VARIANTS or r['arm'] not in pairs.ARMS
            or r['optimizer_steps'] != r['budget']['total_updates']):
        raise ValueError('Own complete E-style arm is required')
    sources = code_paths(sft.__file__)
    verify_code(r, e, sources=sources)
    args = SimpleNamespace(city=r['city'], variant=r['variant'], arm=r['arm'], corpus=owned(Path(r['corpus'])),
                           corpus_sha256=r['corpus_sha256'], verification=owned(Path(r['verification'])),
                           verification_sha256=r['verification_sha256'], engineering_run=a.engineering_run,
                           gpu=r['gpu'])
    fields = ('city', 'variant', 'task', 'arm', 'sdpa_backend', 'corpus_sha256', 'verification_sha256', 'host')
    expected = {k: r[k] for k in fields}
    dataset, tokenizer, vocabulary = sft.bind_inputs(args, expected, e)
    for key in (*sft.CONTRACT, 'complete_epoch_samplers'):
        if r[key] != expected[key]:
            raise ValueError('Verified training inputs differ: ' + key)
    sft.bind_engineering(args, expected, e, sources)
    if expected['engineering_run_sha256'] != r['engineering_run_sha256']:
        raise ValueError('Training used a different engineering receipt')
    weights, exported, exported_vocab = adapter_assets(a.sft_run, r, e)
    if (exported_vocab != vocabulary or exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or exported.special_tokens_map != tokenizer.special_tokens_map):
        raise ValueError('Training export tokenizer differs from paired corpus')
    journal = a.sft_run/'steps.jsonl'
    e.check(journal)
    with journal.open() as f:
        audit = verify_pilot10_step_stream(map(json.loads, f), dataset.canonical_ids, dataset.target_tokens,
                                         r['epochs'])
    if audit['last_step'] != r['last_step'] or audit['supervised_tokens_per_epoch'] != r['per_arm_target_tokens']:
        raise ValueError('Actual optimizer journal did not match the paired supervision ledger')
    binding = {k: r[k] for k in sft.CONTRACT}
    state = check_checkpoints(a.sft_run, r, audit, e, weights, binding=binding)
    model = restore_model(r, vocabulary)
    validate_adapter_config(model, a.sft_run/'adapter')
    validate_optimizer_layout(state, model, total_steps=r['budget']['total_updates'])
    del state
    model = load_adapter_exact(model, weights)
    ids = tokenizer.encode('Global motion style: ', add_special_tokens=False)
    ids += [vocabulary['neutral_style_id'], vocabulary['style_ids'][0], vocabulary['style_ids'][-1]]
    probe = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        out = model(input_ids=probe, attention_mask=torch.ones_like(probe), use_cache=True, return_dict=True)
    if (tuple(out.logits.shape) != (1, len(ids), len(tokenizer)) or not torch.isfinite(out.logits).all()
            or out.past_key_values.get_seq_length() != len(ids)):
        raise ValueError('Restored cached style-token forward failed')
    audit['checkpoints_verified'] = len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True, final_adapter_equals_epoch2=True, adapter_tensors=len(weights),
                 canonical_train_visits=2*len(dataset))
    return dict(city=r['city'], variant=r['variant'], arm=r['arm'], corpus=r['corpus'],
                corpus_sha256=r['corpus_sha256'], verification=r['verification'],
                verification_sha256=r['verification_sha256'], source_git_revision=r['git_revision'],
                training_audit=audit, synthetic_cache_probe=dict(finite_logits=True, input_tokens=len(ids)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('sft-run', 'engineering-run', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--sft-sha256', required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('E-style terminal verification requires CPU only')
    a.sft_run, a.engineering_run, a.output = map(owned, (a.sft_run, a.engineering_run, a.output))
    torch.set_num_threads(1)
    git = revision()
    e = Evidence()
    hashes = {n: sha256(ROOT/n) for n in code_paths(__file__)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        f.write('{}\n')
    r = dict(kind=KIND, status='running', git_revision=git, source_run_sha256=a.sft_sha256,
             sft_run=str(a.sft_run), gpu_hours=0, seed=pairs.SEED, test_dispatch_allowed=False,
             source_code_sha256=hashes, started_utc=datetime.now(timezone.utc).isoformat(),
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(a.output, r)
    try:
        r.update(verify(a, e))
        e.recheck()
        if any(sha256(ROOT/n) != h for n,h in hashes.items()):
            raise ValueError('Terminal verification code changed')
        r.update(status='passed', source_sha256=e.hashes.copy())
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(a.output, r)


if __name__ == '__main__':
    main()
