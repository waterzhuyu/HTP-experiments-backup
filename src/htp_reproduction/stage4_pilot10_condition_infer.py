"""Generate paired native and shuffled conditions with one frozen H4 adapter."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import GenerationConfig, LogitsProcessorList

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .diagnose_pilot10_sft_replay import idle_unreserved
from .gpu_guard import claim_gpus
from .stage2_inference_core import emitted_tokens, generation_config, write_prediction_shard
from .stage2_pilot10_model_source import owned
from .stage3_e5_pilot10_training import code_paths, verify_code
from .stage3_e_style_pilot10_infer import PerRequestSampler, SAMPLING
from . import stage4_pilot10_condition_shuffle as shuffle
from .stage4_pilot10_val_inference import DECODER_SCHEMA, frozen_eval_plan, trained_inputs
from .stage4_pilot10_val_inputs import ValidationPacket, model_inputs
from .stage4_pilot10_val_preflight import BATCH_SIZE, GENERATE, VARIANTS

KIND = 'stage4_pilot10_condition_shuffle_inference'
ARMS = ('original', 'shuffled')
CHUNK = 256


def inputs(a):
    evidence = Evidence()
    receipt_path = a.plan / 'run.json'
    evidence.check(receipt_path, a.plan_sha256)
    plan = evidence.record(receipt_path)
    if (plan.get('kind') != shuffle.KIND or plan.get('status') != 'completed'
            or plan.get('split') != 'validation' or plan.get('seed') != shuffle.SEED
            or plan.get('test_dispatch_allowed') is not False or plan.get('validation_model_calls') != 0
            or set(plan.get('tasks', {})) != set(GENERATE)):
        raise ValueError('An exact completed validation prompt permutation is required')
    source = plan['sources'][a.variant]
    packet = ValidationPacket(source['packet'], source['packet_sha256'])
    e = packet.evidence
    e.check(receipt_path, a.plan_sha256)
    verify_code(plan, e, paths=code_paths(shuffle.__file__))
    if (packet.record['city'], packet.record['variant']) != (plan['city'], a.variant):
        raise ValueError('Permutation and packet identities differ')
    a.val_preflight = owned(Path(plan['val_preflight']))
    a.val_preflight_sha256 = plan['val_preflight_sha256']
    budgets, _ = frozen_eval_plan(a, packet)
    reserve = budgets[a.task]
    spec = plan['tasks'][a.task]
    if (spec['assignment'] != a.task + '.npz' or spec['changed_prompts_all_variants'] != len(packet.ids)
            or spec['rows'] != len(packet.ids)):
        raise ValueError('Shuffled condition ledger must cover the exact validation population')
    path = a.plan / spec['assignment']
    e.check(path, spec['assignment_sha256'])
    with np.load(path, allow_pickle=False) as table:
        if set(table.files) != {'traj_id', 'donor_traj_id'}:
            raise ValueError('Unexpected condition permutation fields')
        ids, donors = table['traj_id'], table['donor_traj_id']
    if (not np.array_equal(packet.ids, ids) or donors.shape != ids.shape or donors.dtype != ids.dtype
            or not np.array_equal(np.sort(donors), ids) or np.any(donors == ids)):
        raise ValueError('Conditions must exchange trips with no fixed points')
    permutation = np.searchsorted(ids, donors)
    original = [row for batch in packet.batches(a.task, BATCH_SIZE) for row in batch]
    shuffled = shuffle.paired_rows(original, permutation)
    if any(lhs['prompt_sha256'] == rhs['prompt_sha256'] for lhs, rhs in zip(original, shuffled, strict=True)):
        raise ValueError('Supplied condition must change for every trip')
    return packet, reserve, dict(original=original, shuffled=shuffled), permutation, spec['variants'][a.variant]


def random_seed(city, task, trip):
    key = f's4-condition|{shuffle.SEED}|{city}|{task}|{trip}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') >> 1


def generate(model, tokenizer, rows, packet, reserve, config, task, device):
    batch = model_inputs(rows, packet, reserve, device)
    ids = batch['input_ids']
    width = ids.shape[1]
    seeds = [random_seed(packet.record['city'], task, row['traj_id']) for row in rows]
    sampling = LogitsProcessorList([PerRequestSampler(seeds, reserve, width, device)])
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        outputs = model.generate(input_ids=ids, attention_mask=batch['attention_mask'],
                                 generation_config=config, logits_processor=sampling, logits_to_keep=1,
                                 do_sample=False, temperature=1., top_k=50, top_p=1.).sequences
    if not torch.equal(outputs[:, :width], ids):
        raise ValueError('Generated prefix differs from the supplied condition')
    results = []
    for row, tokens in zip(rows, outputs[:, width:].cpu().tolist(), strict=True):
        result = emitted_tokens(tokens, eos_ids=config.eos_token_id, pad_id=config.pad_token_id, capacity=reserve)
        atoms = result['generated_token_ids']
        result['answer_text'] = tokenizer.decode(atoms[:-1] if result['stopped_on_eos'] else atoms,
                                                 skip_special_tokens=False, clean_up_tokenization_spaces=False)
        results.append({k: row[k] for k in ('traj_id', 'prefix_tokens', 'match_status', 'prompt_sha256')} | result)
    return results, ids.numel()


def run_arm(a, r, arm, rows, model, tokenizer, packet, budget, config, device, out):
    out.mkdir()
    pending, shards = [], []
    reserve = budget['reserved_output_tokens']
    completed = prefix_tokens = padded = output_tokens = capped = 0
    started = time.monotonic()
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        results, slots = generate(model, tokenizer, batch, packet, reserve, config, a.task, device)
        prefix_tokens += sum(row['prefix_tokens'] for row in results)
        output_tokens += sum(row['generated_tokens'] for row in results)
        capped += sum(row['hit_generation_cap'] for row in results)
        padded += slots
        completed += len(batch)
        pending.extend(results)
        if len(pending) == CHUNK or completed == len(rows):
            path = out / f'chunk_{len(shards):06d}.parquet'
            write_prediction_shard(path, pending, DECODER_SCHEMA)
            shards.append(dict(file=path.name, rows=len(pending), sha256=sha256(path)))
            pending.clear()
            r['progress'] = dict(arm=arm, completed_samples=completed)
            dump_json(a.output / 'run.json', r)
            print(arm, completed, 'of', len(rows), flush=True)
    if (completed, prefix_tokens, padded) != (budget['rows'], budget['prefix_tokens'], budget['padded_input_slots']):
        raise ValueError('Actual condition budgets differ from the CPU preflight')
    return dict(rows=completed, prefix_tokens=prefix_tokens, padded_input_slots=padded, output_tokens=output_tokens,
                capped_samples=capped, inference_seconds=time.monotonic() - started, shards=shards)


def run(a, r):
    packet, reserve, requests, _, budgets = inputs(a)
    model, tokenizer, _, trained = trained_inputs(a, packet)
    core = generation_config(model, tokenizer, reserve)
    config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, return_dict_in_generate=True,
                              max_new_tokens=reserve, eos_token_id=core.eos_token_id,
                              pad_token_id=core.pad_token_id, bos_token_id=core.bos_token_id)
    r.update(city=packet.record['city'], val_packet_sha256=packet.digest, requested_per_arm=len(packet.ids),
             sft_arm=trained['arm'], sft_terminal=str(a.terminal), sft_terminal_sha256=a.terminal_sha256,
             fixed_reservation=reserve, sampling=SAMPLING, generation_config=config.to_dict())
    with claim_gpus([a.gpu]), sdpa_kernel(SDPBackend.MATH):
        r['launch_idle_recheck'] = idle_unreserved(a.gpu)
        r['_gpu_clock'] = time.monotonic()
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        model = model.to(device)
        if model.training or any(p.requires_grad for p in model.parameters()) or not model.config.use_cache:
            raise ValueError('Condition comparison requires the frozen audited adapter')
        for arm in ARMS:
            r['arms'][arm] = run_arm(a, r, arm, requests[arm], model, tokenizer, packet, budgets[arm],
                                     config, device, a.output / arm)
            dump_json(a.output / 'run.json', r)
        torch.cuda.synchronize(device)
    packet.evidence.recheck()
    r['source_sha256'] = packet.evidence.hashes.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=GENERATE, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    for name in ('plan', 'train-packet', 'terminal', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('plan-sha256', 'terminal-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    a = parser.parse_args()
    if a.gpu < 0 or os.environ.get('CUDA_VISIBLE_DEVICES') != str(a.gpu):
        parser.error('Expose the one selected idle CUDA device')
    torch.set_num_threads(2)
    for name in ('plan', 'train_packet', 'terminal', 'output'):
        setattr(a, name, owned(getattr(a, name)))
    r = dict(kind=KIND, status='running', plan=str(a.plan), plan_sha256=a.plan_sha256, variant=a.variant, task=a.task,
             seed=shuffle.SEED, split='validation', test_dispatch_allowed=False, gpu=a.gpu, git_revision=revision(),
             source_code_sha256={n: sha256(ROOT / n) for n in code_paths(__file__)},
             command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]], arms={},
             started_utc=datetime.now(timezone.utc).isoformat())
    a.output.mkdir(parents=True, exist_ok=False)
    dump_json(a.output / 'run.json', r)
    try:
        run(a, r)
        if any(sha256(ROOT / name) != digest for name, digest in r['source_code_sha256'].items()):
            raise ValueError('Condition evaluation code changed')
        r['status'] = 'completed'
    except BaseException:
        r.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        start = r.pop('_gpu_clock', None)
        r.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                 gpu_hours=(time.monotonic() - start) / 3600 if start else 0)
        dump_json(a.output / 'run.json', r)


if __name__ == '__main__':
    main()
