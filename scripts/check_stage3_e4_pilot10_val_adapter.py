#!/usr/bin/env python3
"""Verify a certified E3-c student and its complete public VAL input on CPU."""

import argparse
import os
from pathlib import Path
import sys

import torch

from htp_reproduction.common import dump_json, revision, sha256
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e4_pilot10_eval import get_sources, model_for_eval, requests
from htp_reproduction.stage3_e2_pilot10_route_sft import utcnow


def verify(args):
    evidence = Evidence()
    packet, inputs, folder, given, understanding, tokenizer, ids = get_sources(args, evidence)
    rows_by_task = {}
    for task in ('next_road', 'given_route'):
        args.task = task
        rows, digest = requests(args, evidence, packet, inputs, folder, given, understanding, tokenizer, ids)
        rows_by_task[task] = dict(requested=len(rows), labeled=sum(row['has_label'] for row in rows),
                                  public_layout_sha256=digest)
    model, trained = model_for_eval(args, evidence, packet, tokenizer)
    model.eval()
    if (not trained['counts_for_formal_comparison'] or trained['optimizer_steps'] != trained['planned_updates']
            or trained['arm'] != args.arm):
        raise ValueError('An exact completed formal E4 fit is required')
    prefix = tokenizer.encode('Trajectory:', add_special_tokens=False)
    prefix += tokenizer.convert_tokens_to_ids(['<road_0>', '<road_1>'])
    values = torch.tensor([prefix], dtype=torch.long)
    with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
        result = model(input_ids=values, attention_mask=torch.ones_like(values), use_cache=True, return_dict=True)
    if (tuple(result.logits.shape) != (1, len(prefix), len(tokenizer)) or not torch.isfinite(result.logits).all()
            or result.past_key_values.get_seq_length() != len(prefix)):
        raise ValueError('Restored student failed the synthetic decode cache probe')
    evidence.recheck()
    return dict(kind='stage3_e4_pilot10_val_adapter_readiness', status='passed', variant='E3-c',
                city=packet['city'], arm=args.arm, seed=42, split='validation', gpu_hours=0,
                test_dispatch_allowed=False, real_validation_model_calls=0, attempted_training_steps=0,
                formal_training_steps=trained['optimizer_steps'], packet_sha256=args.packet_sha256,
                sft_sha256=args.sft_sha256, terminal_sha256=args.terminal_sha256, tasks=rows_by_task,
                synthetic_cache_probe=dict(tokens=len(prefix), finite_logits=True), source_sha256=evidence.hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('baseline', 'distill', 'distill_weak'), required=True)
    for name in ('packet', 'sft-run', 'terminal', 'output'):
        parser.add_argument('--' + name, type=owned, required=True)
    for name in ('packet', 'sft', 'terminal'):
        parser.add_argument(f'--{name}-sha256', required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('CPU adapter verification requires empty CUDA visibility')
    if args.output.exists():
        raise FileExistsError(args.output)
    git = revision()
    torch.set_num_threads(1)
    record = verify(args)
    record.update(git_revision=git, check_source_sha256=sha256(Path(__file__)), finished_utc=utcnow(),
                  command=['uv', 'run', '--frozen', 'python', 'scripts/check_stage3_e4_pilot10_val_adapter.py',
                           *sys.argv[1:]])
    dump_json(args.output, record)
    print(record['tasks'], record['synthetic_cache_probe'], flush=True)


if __name__ == '__main__':
    main()
