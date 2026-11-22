#!/usr/bin/env python3
"""Replay both frozen E3-a condition arms on CPU without loading any adapter."""

import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from htp_reproduction.common import ROOT, dump_json, revision
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage4_pilot10_condition_infer import ARMS, inputs
from htp_reproduction.stage4_pilot10_condition_shuffle import verify_batches

PLANS = {
    'chengdu': ('991542d44cf4174d2d68b1821bdbb8a9accc67f8911b93880e52cadae2cb5cec', 2605),
    'porto': ('aa30de0f57bcb3e1ffa7422b15c78f4ca7b93378a37d8aaac475306eb7330a94', 2422),
}
TASKS = ('given_route', 'origin_destination')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--city', choices=PLANS, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        p.error('Condition check requires empty CUDA visibility')
    torch.set_num_threads(1)
    out = owned(a.output)
    if out.exists():
        raise FileExistsError(out)
    plan = owned(Path(f'artifacts/checks/stage4_{a.city}_pilot10_condition_shuffle_seed42_20261122_attempt3'))
    plan_sha, count = PLANS[a.city]
    tasks = {}
    for task in TASKS:
        opts = SimpleNamespace(plan=plan, plan_sha256=plan_sha, variant='E3-a', task=task)
        packet, reserve, requests, _, budgets = inputs(opts)
        if packet.record['city'] != a.city or len(packet.ids) != count or reserve != 768:
            raise ValueError('Frozen E3-a condition inputs differ from the city protocol')
        replayed = {arm: verify_batches(requests[arm], packet, reserve) for arm in ARMS}
        lengths_changed = sum(left['prefix_tokens'] != right['prefix_tokens']
                              for left, right in zip(requests['original'], requests['shuffled'], strict=True))
        replayed['rows_with_different_prefix_length'] = lengths_changed
        if replayed != budgets:
            raise ValueError('Actual public conditions differ from the recorded paired tensor budgets')
        evidence = packet.evidence
        if any(name.endswith('/validation_labels.npz') for name in evidence.hashes):
            raise ValueError('Condition preflight must not open evaluation labels')
        evidence.recheck()
        tasks[task] = replayed
    dump_json(out, dict(kind='stage4_pilot10_e3a_condition_dispatch_preflight', status='passed',
        city=a.city, variant='E3-a', split='validation', seed=42, gpu_hours=0, validation_model_calls=0,
        test_dispatch_allowed=False, requests_per_arm=count, plan=str(plan), plan_sha256=plan_sha,
        tasks=tasks, git_revision=revision(),
        command=['uv', 'run', '--frozen', 'python', str(Path(__file__).resolve().relative_to(ROOT)), *sys.argv[1:]]))
    print(f'{a.city}: {count} paired requests per task, two complete task replays.')


if __name__ == '__main__':
    main()
