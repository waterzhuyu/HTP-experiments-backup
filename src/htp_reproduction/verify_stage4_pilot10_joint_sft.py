"""Audit the complete physical H4 SFT run before exposing its adapter to VAL."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import traceback

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer

from .common import ROOT, dump_json, revision, sha256
from . import stage4_pilot10_continuous_inputs as continuous
from . import stage4_pilot10_backbone_initialization as backbone
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_sft_source import pin_owned_files, validate_adapter_config, validate_optimizer_layout
from .stage2_sft_core import CONFIG, build_model
from .stage2_sft_source import load_adapter_exact, training_payload
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage4_pilot10_joint_schedule import ALL_TASKS, ARMS
from .stage4_pilot10_joint_sft_run import BASE_MODEL, bind_token_initialization, expected_trace, vocab_and_base
from .stage4_pilot10_train_stream import JointTrainPacket


def audit_continuous_steps(rows, packet, arm, binder):
    for row in rows:
        event = row['preflight']
        start = event['offset']
        scheduled = packet.schedules[arm][event['epoch'] - 1, start:start + event['samples']]
        total = 0
        for task, trip in scheduled.tolist():
            name = ALL_TASKS[task]
            if name in binder.tasks:
                ids, offsets, positions = binder.tasks[name]
                selected = continuous.locate(ids, offsets, trip)
                total += (selected.stop - selected.start) * positions.shape[1]
        if row.get('continuous_prompt_slots') != total:
            raise ValueError('Actual continuous replacements differ from the authenticated update schedule')
        yield row


def audit_steps(events, trace):
    checkpoints = {}
    totals = dict(updates=0, samples=0, target_tokens=0, context_tokens=0)
    for index, (row, expected) in enumerate(zip(events, trace, strict=True), 1):
        n = expected['samples']
        if (row['preflight'] != expected or expected['update'] != index
                or row['samples'] != n or row['microbatches'] != math.ceil(n / CONFIG['microbatch'])
                or row['supervised_tokens'] != expected['target_tokens']
                or any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0
                       for key in ('seconds', 'loss', 'learning_rate', 'gradient_norm'))):
            raise ValueError('Actual optimizer journal differs from attested task, trip or assistant tokens')
        epoch = expected['epoch']
        end_of_epoch = index == len(trace) or trace[index]['epoch'] != epoch
        if end_of_epoch or index % 500 == 0:
            name = f'epoch_{epoch:03d}' if end_of_epoch else f'update_{index:06d}'
            checkpoints[name] = dict(global_step=index, epoch=epoch, next_offset=expected['offset'] + n)
        totals['updates'] += 1
        totals['samples'] += n
        totals['target_tokens'] += row['supervised_tokens']
        totals['context_tokens'] += expected['context_tokens']
        last_row = row
    if not totals['updates']:
        raise ValueError('The training journal is empty')
    return totals, checkpoints, last_row


def audit_checkpoints(path, record, positions, evidence):
    root = path / 'checkpoints'
    if set(positions) != {p.name for p in root.iterdir()}:
        raise ValueError('Missing or extra H4 training checkpoint')
    epochs = []
    for name, progress in positions.items():
        folder = root / name
        meta_path = folder / 'checkpoint.json'
        meta = evidence.record(meta_path)
        if (folder.resolve() != folder or meta.get('kind') != 'stage2_sft_training_checkpoint'
                or meta.get('contract') != record['contract'] or meta.get('progress') != progress
                or meta.get('saved_base_weights') is not False):
            raise ValueError('H4 checkpoint location, contract or optimizer position differs')
        current = dict(path=str(folder), state_sha256=meta['state_sha256'])
        pin_owned_files(evidence, folder, {
            'checkpoint.json': evidence.hashes[str(meta_path)], 'state.pt': current['state_sha256']})
        if name.startswith('epoch_'):
            epochs.append(dict(epoch=progress['epoch'], step=progress['global_step'], **current))
    if epochs != record['epochs'] or current != record['latest_checkpoint']:
        raise ValueError('Checkpoint receipts do not name the journal positions')
    # This is the run's own authenticated checkpoint, whose RNG state includes numpy objects.
    state = torch.load(root / name / 'state.pt', map_location='cpu', weights_only=False)
    return state, positions[name]


def audit_run(path, digest, packet, preflight, preflight_sha):
    path = owned(path)
    e = packet.evidence
    e.check(path / 'run.json', digest)
    r = e.record(path / 'run.json')
    arm = r.get('arm')
    if (r.get('kind') != 'stage4_pilot10_joint_sft_full' or r.get('status') != 'completed'
            or r.get('mode') != 'full' or r.get('seed') != 42 or r.get('test_dispatch_allowed') is not False
            or arm not in ARMS or not r.get('gpu_hours', 0) > 0):
        raise ValueError('Own completed H4 GPU arm required')
    runner = ROOT / 'src/htp_reproduction/stage4_pilot10_joint_sft_run.py'
    sources = code_paths(runner)
    verify_code(r, e, paths=sources)
    schedule = packet.record['arms'][arm]
    trace = expected_trace(preflight, preflight_sha, packet, arm)
    tok, vocabulary, base_files = vocab_and_base(packet)
    contract = r['contract']
    city, variant = packet.record['city'], packet.record['variant']
    prior = contract.get('backbone_initialization')
    expected_config = {**CONFIG, 'epochs': schedule['epochs'],
                       'shuffle': 'Verified predetermined per-task sample streams'}
    if prior is not None:
        if 'token_initialization' in contract or prior != backbone.recipe(prior.get('scheme')):
            raise ValueError('Independent paired backbone recipe required')
        expected_config['resize_mean_resizing'] = False
    required = dict(city=city, variant=variant, packet_sha256=packet.digest, preflight_sha256=preflight_sha,
                    arm=arm, base_model_sha256=base_files, planned_updates=len(trace), sdpa_backend='math')
    if (r['city'] != city or r['variant'] != variant or r['budget'] != schedule
            or any(contract.get(k) != v for k, v in required.items())
            or contract['config'] != expected_config):
        raise ValueError('H4 saved run differs from independently authenticated recipe')
    binder = None
    if 'continuous_inputs' in contract:
        if prior is not None or 'token_initialization' in contract:
            raise ValueError('Continuous inputs must be an isolated training ablation')
        binder = continuous.matched_inputs(contract['continuous_inputs'], packet.digest, None, 'train', e)
    initial = contract.get('token_initialization')
    if initial is not None:
        found, _ = bind_token_initialization(initial['folder'], initial['receipt_sha256'], initial['scheme'],
                                             packet, vocabulary)
        if found != initial:
            raise ValueError('Token initialization plan differs from the training contract')
    gate_path = owned(r['engineering_run']) / 'run.json'
    e.check(gate_path, r['source_sha256'][str(gate_path)])
    gate = e.record(gate_path)
    if (gate['kind'] != 'stage4_pilot10_joint_sft_engineering' or gate['status'] != 'completed'
            or gate['contract'] != contract or gate['checkpoint_replay']['passed'] is not True):
        raise ValueError('Matching physical GPU engineering checkpoint replay required')
    verify_code(gate, e, paths=sources)
    journal = path / 'steps.jsonl'
    e.check(journal, r['steps_sha256'])
    with journal.open() as f:
        events = map(json.loads, f)
        if binder is not None:
            events = audit_continuous_steps(events, packet, arm, binder)
        totals, positions, last = audit_steps(events, trace)
    if (totals != dict(updates=schedule['planned_optimizer_steps'], samples=schedule['train_examples'],
                      target_tokens=schedule['target_tokens'], context_tokens=schedule['context_tokens'])
            or r['optimizer_steps'] != totals['updates'] or r['trained_target_tokens'] != totals['target_tokens']
            or r['last_step'] != last):
        raise ValueError('Terminal counters differ from the authenticated optimizer journal')
    adapter_dir = path / 'adapter'
    if r['adapter'] != str(adapter_dir):
        raise ValueError('Adapter must belong to this trained arm')
    pin_owned_files(e, adapter_dir, r['adapter_sha256'], required=(
        'adapter_model.safetensors', 'adapter_config.json', 'shared_vocabulary.json',
        'tokenizer.json', 'tokenizer_config.json'))
    exported = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True, trust_remote_code=False)
    if (json.loads((adapter_dir / 'shared_vocabulary.json').read_text()) != vocabulary
            or tok.backend_tokenizer.to_str() != exported.backend_tokenizer.to_str()
            or tok.special_tokens_map != exported.special_tokens_map
            or any(getattr(tok, k) != getattr(exported, k) for k in
                   ('chat_template', 'padding_side', 'truncation_side', 'model_max_length'))):
        raise ValueError('Exported H4 tokenizer differs from the training packet tokenizer')
    state, progress = audit_checkpoints(path, r, positions, e)
    adapter = load_file(str(adapter_dir / 'adapter_model.safetensors'), device='cpu')
    if prior is None:
        model, layout = build_model(BASE_MODEL, vocabulary, torch.device('cpu'))
    else:
        model, layout = backbone.build(BASE_MODEL, vocabulary, torch.device('cpu'), prior)
    if layout != r['model']:
        raise ValueError('Fresh Qwen LoRA parameter layout differs from the trained model')
    training_payload(state, progress=progress, adapter=adapter,
                     trainable_tensors=len(layout['trainable_parameters']))
    validate_optimizer_layout(state, model, total_steps=len(trace))
    validate_adapter_config(model, adapter_dir)
    model = load_adapter_exact(model, adapter)
    e.recheck()
    return model, exported, r, dict(totals, checkpoints=len(positions), adapter_tensors=len(adapter),
                                   final_adapter_equals_last_epoch=True, optimizer_layout_verified=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('packet', 'preflight', 'sft-run', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    for key in ('packet-sha256', 'preflight-sha256', 'sft-run-sha256'):
        p.add_argument('--' + key, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Terminal audit is CPU only')
    torch.set_num_threads(1)
    output = owned(a.output)
    hashes = {name: sha256(ROOT / name) for name in code_paths(__file__)}
    r = dict(kind='stage4_pilot10_joint_sft_terminal', status='running', git_revision=revision(),
             source_code_sha256=hashes, seed=42, gpu_hours=0, test_dispatch_allowed=False,
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
             sft_run=str(owned(a.sft_run)), sft_run_sha256=a.sft_run_sha256,
             started_utc=datetime.now(timezone.utc).isoformat())
    with output.open('x') as f:
        json.dump(r, f)
    try:
        packet = JointTrainPacket(a.packet, a.packet_sha256)
        model, tok, run, audit = audit_run(a.sft_run, a.sft_run_sha256, packet, a.preflight, a.preflight_sha256)
        ids = torch.tensor([tok.encode('Trajectory:', add_special_tokens=False) +
                            tok.convert_tokens_to_ids(['<road_0>', '<a_0>', '<b_0>', '<dur_0>'])])
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
        if (result.logits.shape != (1, ids.shape[1], len(tok)) or not bool(torch.isfinite(result.logits).all())
                or result.past_key_values is None):
            raise ValueError('Frozen exported model failed its CPU forward check')
        if any(sha256(ROOT / name) != digest for name, digest in hashes.items()):
            raise ValueError('Terminal audit source changed')
        for name in ('token_initialization', 'backbone_initialization', 'continuous_inputs'):
            if name in run['contract']:
                r[name] = run['contract'][name]
        packet.evidence.recheck()
        r.update(status='passed', city=run['city'], variant=run['variant'], arm=run['arm'],
                 audit=audit, adapter=run['adapter'], source_sha256=packet.evidence.hashes)
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        r['finished_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(output, r)


if __name__ == '__main__':
    main()
