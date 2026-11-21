"""Freeze paired prompt permutations for the stage-four generation control."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

from .common import ROOT, dump_json, revision, sha256
from .h1_sources import Evidence
from .stage2_pilot10_model_source import owned
from .stage2_pilot10_task_corpus import pin
from .stage3_e5_pilot10_training import code_paths
from .stage4_pilot10_val_inference import frozen_eval_plan
from .stage4_pilot10_val_inputs import ValidationPacket, model_inputs
from .stage4_pilot10_val_preflight import BATCH_SIZE, CITIES, GENERATE, VARIANTS

KIND = 'stage4_pilot10_condition_shuffle_plan'
SEED = 42
ATTEMPTS = 2048


def donors(prompt_sha256, rng):
    n = prompt_sha256.shape[1]
    recipients = np.arange(n)
    if n < 2:
        raise ValueError('A prompt permutation needs at least two validation trips')
    for attempt in range(1, ATTEMPTS + 1):
        source = rng.permutation(n)
        if np.all(source != recipients) and np.all(prompt_sha256[:, source] != prompt_sha256):
            return source, attempt
    raise ValueError('No fixed-seed permutation changes every trip prompt across all variants')


def paired_rows(rows, permutation):
    return [
        {
            'traj_id': recipient['traj_id'],
            **{key: rows[donor][key] for key in ('input_ids', 'prefix_tokens', 'match_status', 'prompt_sha256')},
        }
        for recipient, donor in zip(rows, permutation, strict=True)
    ]


def verify_batches(rows, packet, reserve):
    device = torch.device('cpu')
    slots = batches = 0
    for offset in range(0, len(rows), BATCH_SIZE):
        batch = rows[offset:offset + BATCH_SIZE]
        tensors = model_inputs(batch, packet, reserve, device)
        lengths = tensors['attention_mask'].sum(dim=1)
        if lengths.tolist() != [row['prefix_tokens'] for row in batch]:
            raise ValueError('Shuffled model input lost part of a prompt')
        slots += tensors['input_ids'].numel()
        batches += 1
    return dict(rows=len(rows), batches=batches, prefix_tokens=sum(r['prefix_tokens'] for r in rows),
                padded_input_slots=slots, reserved_output_tokens=reserve)


def freeze(args, record):
    evidence = Evidence()
    evidence.check(args.val_preflight, args.val_preflight_sha256)
    plan = evidence.record(args.val_preflight)
    sources = {}
    packets = {}
    for variant in VARIANTS:
        p = plan['arms'][args.city + '/' + variant]
        packet = ValidationPacket(p['packet'], p['packet_sha256'])
        if (packet.record['city'], packet.record['variant']) != (args.city, variant):
            raise ValueError('The preflight packet belongs to another city or variant')
        if packets and not np.array_equal(packet.ids, packets[VARIANTS[0]][0].ids):
            raise ValueError('The three tokenizers must share the exact canonical VAL trips')
        budgets, _ = frozen_eval_plan(args, packet)
        packets[variant] = packet, budgets
        sources[variant] = dict(packet=str(packet.root), packet_sha256=packet.digest)

    canonical = packets[VARIANTS[0]][0].ids
    rng = np.random.default_rng(np.random.SeedSequence([SEED, CITIES.index(args.city)]))
    for task in GENERATE:
        rows = {v: [row for batch in packet.batches(task, BATCH_SIZE) for row in batch]
                for v, (packet, _) in packets.items()}
        hashes = np.array([[row['prompt_sha256'] for row in rows[v]] for v in VARIANTS], dtype='S64')
        perm, attempt = donors(hashes, rng)
        variants = {}
        for v, (packet, budget) in packets.items():
            original = rows[v]
            shuffled = paired_rows(original, perm)
            clean = verify_batches(original, packet, budget[task])
            changed = verify_batches(shuffled, packet, budget[task])
            expected_tokens = packet.record['tasks'][task]['prefix_tokens']
            if (clean['prefix_tokens'] != expected_tokens or changed['prefix_tokens'] != expected_tokens
                    or [row['traj_id'] for row in shuffled] != canonical.tolist()):
                raise ValueError('Prompt permutation changed validation IDs or the total input budget')
            variants[v] = dict(
                original=clean, shuffled=changed,
                rows_with_different_prefix_length=sum(a['prefix_tokens'] != b['prefix_tokens']
                                                      for a, b in zip(original, shuffled, strict=True)),
            )
        path = args.output / (task + '.npz')
        with path.open('xb') as file:
            np.savez(file, traj_id=canonical, donor_traj_id=canonical[perm])
        record['tasks'][task] = dict(rows=len(canonical), accepted_permutation_attempt=attempt,
                                     changed_prompts_all_variants=len(canonical), variants=variants,
                                     assignment=path.name, assignment_sha256=sha256(path))
    for packet, _ in packets.values():
        pin(evidence, packet.evidence.hashes)
    evidence.recheck()
    record.update(sources=sources, source_sha256=evidence.hashes.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES, required=True)
    parser.add_argument('--val-preflight', type=Path, required=True)
    parser.add_argument('--val-preflight-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Prompt permutation preflight is CPU only')
    torch.set_num_threads(1)
    args.val_preflight, args.output = owned(args.val_preflight), owned(args.output)
    record = dict(kind=KIND, status='running', city=args.city, split='validation', seed=SEED,
                  test_dispatch_allowed=False, validation_model_calls=0, gpu_hours=0,
                  git_revision=revision(), source_code_sha256={n: sha256(ROOT / n) for n in code_paths(__file__)},
                  val_preflight=str(args.val_preflight), val_preflight_sha256=args.val_preflight_sha256,
                  rng='PCG64, SeedSequence([42, city index]), first usable permutation per task in fixed order',
                  tasks={}, command=['uv', 'run', '--frozen', 'python', '-m', __spec__.name, *sys.argv[1:]],
                  started_utc=datetime.now(timezone.utc).isoformat())
    args.output.mkdir(parents=True, exist_ok=False)
    dump_json(args.output / 'run.json', record)
    try:
        freeze(args, record)
        if any(sha256(ROOT / name) != sha for name, sha in record['source_code_sha256'].items()):
            raise ValueError('Condition permutation source changed')
        record['status'] = 'completed'
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        record['ended_utc'] = datetime.now(timezone.utc).isoformat()
        dump_json(args.output / 'run.json', record)


if __name__ == '__main__':
    main()
