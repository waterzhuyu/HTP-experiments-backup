"""Verify a finished E2 SFT against its TRAIN journal, checkpoint and adapter."""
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
from .stage2_sft_core import build_model
from .stage2_sft_source import finite_adapter, load_adapter_exact, training_payload
from .stage3_e2_pilot10_route_sft import BASE_MODEL, DOMAINS, KIND, REPRESENTATIONS, contract, corpus_inputs, utcnow
from .stage3_e5_pilot10_training import code_paths, verify_code


TERMINAL_KIND = 'stage3_e2_pilot10_qwen_route_sft_terminal'
TRAIN_ENTRY = ROOT / 'src/htp_reproduction/stage3_e2_pilot10_route_sft.py'


def check_run(path, digest, e):
    path = owned(path)
    e.check(path / 'run.json', digest)
    r = e.record(path / 'run.json')
    required = dict(kind=KIND, status='completed', mode='full', output=str(path), seed=42,
                    population_policy=POLICY, data_fraction=.1, test_dispatch_allowed=False,
                    completed_epochs=2, all_selected_training_completed=True,
                    engineering_only=False, sdpa_backend='math')
    if (any(r.get(k) != value for k, value in required.items())
            or r.get('domain') not in DOMAINS or r.get('representation') not in REPRESENTATIONS
            or r['optimizer_steps'] != r['budget']['total_updates']):
        raise ValueError('Own completed E2 two-epoch SFT required')
    verify_code(r, e, paths=code_paths(TRAIN_ENTRY))
    return r


def load_final_adapter(path, record, evidence):
    folder = path / 'adapter'
    if record['adapter'] != str(folder):
        raise ValueError('Final adapter belongs to another experiment')
    pin_owned_files(evidence, folder, record['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'vocabulary.json',
        'tokenizer.json', 'tokenizer_config.json',
    ))
    adapter = load_file(str(folder / 'adapter_model.safetensors'), device='cpu')
    finite_adapter(adapter)
    exported = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    vocabulary = evidence.record(folder / 'vocabulary.json')
    if (exported.convert_tokens_to_ids(vocabulary['added_tokens']) != vocabulary['added_ids']
            or vocabulary['vocabulary_size'] != len(exported) or len(exported) != record['vocabulary']['vocabulary_size']
            or exported.eos_token_id != 151645 or exported.pad_token_id != exported.eos_token_id):
        raise ValueError('Exported Qwen route vocabulary differs from training')
    return adapter, exported, vocabulary


def check_checkpoints(path, r, audit, e, adapter, *, binding=None):
    binding = contract(r) if binding is None else binding
    root = path / 'checkpoints'
    progression = audit['checkpoint_progress']
    if set(progression) != {p.name for p in root.iterdir()}:
        raise ValueError('Unexpected E2 checkpoint schedule')
    for name, progress in progression.items():
        folder = root / name
        manifest = e.record(folder / 'checkpoint.json')
        if (manifest.get('kind') != 'stage2_sft_training_checkpoint' or manifest.get('contract') != binding
                or manifest.get('progress') != progress or manifest.get('saved_base_weights') is not False):
            raise ValueError('Unexpected E2 checkpoint progress, source or contents')
        pin_owned_files(e, folder, {'checkpoint.json': e.hashes[str(folder / 'checkpoint.json')],
                                    'state.pt': manifest['state_sha256']})
        if name.startswith('epoch_'):
            epoch = r['epochs'][int(name[-3:]) - 1]
            if epoch['checkpoint'] != str(folder) or epoch['checkpoint_sha256'] != manifest['state_sha256']:
                raise ValueError('E2 epoch receipt differs')
    periodic = sorted(n for n in progression if n.startswith('update_'))
    if periodic:
        latest = root / periodic[-1]
        if r.get('latest_checkpoint') != dict(path=str(latest), state_sha256=e.hashes[str(latest / 'state.pt')]):
            raise ValueError('E2 periodic checkpoint differs')
    elif r.get('latest_checkpoint') is not None:
        raise ValueError('Unexpected periodic checkpoint in regional E2 run')
    final = root / 'epoch_002' / 'state.pt'
    e.check(final, e.hashes[str(final)])
    state = torch.load(final, map_location='cpu', weights_only=False)
    training_payload(state, progress=progression['epoch_002'], adapter=adapter,
                     trainable_tensors=len(r['model']['trainable_parameters']))
    return state


def restore_model(record, vocabulary):
    model, details = build_model(BASE_MODEL, vocabulary, torch.device('cpu'))
    if details != record['model']:
        raise ValueError('Reconstructed Qwen adapter layout differs from training')
    return model


def verify(a, path, record, e):
    trained = check_run(path, a.sft_sha256, e)
    opts = SimpleNamespace(corpus=owned(Path(trained['corpus'])), corpus_sha256=trained['corpus_sha256'],
                           domain=trained['domain'], representation=trained['representation'])
    expected = dict(domain=opts.domain, representation=opts.representation, corpus_sha256=opts.corpus_sha256)
    dataset, tokenizer, vocabulary = corpus_inputs(opts, e, expected)
    if (contract(trained) != contract(expected) or trained['data_order'] != expected['data_order']
            or trained['complete_epoch_samplers'] != expected['complete_epoch_samplers']):
        raise ValueError('E2 source/optimizer/row identity differs from independent readback')
    eng_path = owned(Path(a.engineering_run))
    e.check(eng_path / 'run.json', trained['engineering_run_sha256'])
    eng = e.record(eng_path / 'run.json')
    if (eng.get('kind') != KIND or eng.get('mode') != 'engineering' or eng.get('status') != 'completed'
            or eng.get('checkpoint_replay', {}).get('passed') is not True or eng['gpu'] != trained['gpu']
            or contract(eng) != contract(trained) or eng['output'] != str(eng_path)):
        raise ValueError('E2 full run must bind its own passed engineering replay')
    adapter, exported, exported_vocab = load_final_adapter(path, trained, e)
    if (exported_vocab != vocabulary or exported.backend_tokenizer.to_str() != tokenizer.backend_tokenizer.to_str()
            or exported.special_tokens_map != tokenizer.special_tokens_map):
        raise ValueError('Saved Qwen tokenizer must be byte-equivalent to the paired TRAIN tokenizer')
    e.check(path / 'steps.jsonl')
    with (path / 'steps.jsonl').open() as f:
        audit = verify_pilot10_step_stream(map(json.loads, f), dataset.canonical_ids, dataset.target_tokens,
                                         trained['epochs'])
    if (audit['last_step'] != trained['last_step']
            or audit['supervised_tokens_per_epoch'] != trained['per_epoch_target_tokens']):
        raise ValueError('Actual E2 stream differs from frozen per-epoch token ledger')
    state = check_checkpoints(path, trained, audit, e, adapter)
    model = restore_model(trained, vocabulary)
    validate_adapter_config(model, path / 'adapter')
    validate_optimizer_layout(state, model, total_steps=trained['budget']['total_updates'])
    del state
    model = load_adapter_exact(model, adapter)
    ids = tokenizer.encode('Road route:', add_special_tokens=False) + vocabulary['added_ids'][:3]
    probe = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(input_ids=probe, attention_mask=torch.ones_like(probe), use_cache=True, return_dict=True)
    if (tuple(result.logits.shape) != (1, len(ids), len(tokenizer)) or not torch.isfinite(result.logits).all()
            or result.past_key_values.get_seq_length() != len(ids)):
        raise ValueError('Exact loaded adapter failed the cached synthetic-text probe')
    audit['checkpoints_verified'] = len(audit.pop('checkpoint_progress'))
    audit.update(optimizer_layout_verified=True, final_adapter_equals_epoch2=True,
                 adapter_tensors=len(adapter), canonical_train_visits=2*len(dataset))
    record.update(source_git_revision=trained['git_revision'], source_domain=trained['domain'],
                  representation=trained['representation'], corpus=trained['corpus'],
                  corpus_sha256=trained['corpus_sha256'], training_audit=audit,
                  synthetic_cache_probe=dict(input_tokens=len(ids), finite_logits=True))
    e.recheck()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sft-run', required=True, type=Path)
    p.add_argument('--sft-sha256', required=True)
    p.add_argument('--engineering-run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('E2 terminal check is CPU only')
    path, output = owned(a.sft_run), owned(a.output)
    git = revision()
    paths = code_paths(__file__)
    torch.set_num_threads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        f.write('{}\n')
    e = Evidence()
    hashes = {x: sha256(ROOT / x) for x in paths}
    record = dict(kind=TERMINAL_KIND, status='running', source_run_sha256=a.sft_sha256, sft_run=str(path),
                  source_code_sha256=hashes, git_revision=git, started_utc=utcnow(), seed=42, gpu_hours=0,
                  test_dispatch_allowed=False,
                  command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]])
    dump_json(output, record)
    try:
        verify(a, path, record, e)
        if any(sha256(ROOT / x) != h for x, h in hashes.items()):
            raise ValueError('E2 terminal code changed during verification')
        record.update(status='passed', artifact_sha256=e.hashes)
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['finished_utc'] = utcnow()
        dump_json(output, record)


if __name__ == '__main__':
    main()
