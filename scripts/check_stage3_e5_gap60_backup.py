#!/usr/bin/env python3
"""Replay native E5 gap60 training inputs and production capacity on the backup host."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import torch

from htp_reproduction import stage3_e5_pilot10_cost as cost
from htp_reproduction import stage3_e5_pilot10_training as train
from htp_reproduction.common import ROOT, dump_json, revision, sha256


LAYOUT = 'rule_gap60s'
PREFLIGHT = {
    'chengdu': '929742296e8e89ad63660325a415c2f0c4784cfb1379693fecb57a9951df3142',
    'porto': 'e7ec16847df29efd8b61ed73ed2a0dba730a263ceef2e0faff057b5634b6afe6',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=PREFLIGHT, required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('This complete input and capacity replay is CPU-only')
    torch.set_num_threads(1)
    city = args.city
    prefix = f'artifacts/checks/stage3_{city}_e5_rule_gap60s_pilot10'
    source = ROOT / f'{prefix}_native_preflight_seed42_20261122_attempt1.json'
    output = ROOT / f'{prefix}_native_3090s_readiness_seed42_20261122_attempt1.json'
    if sha256(source) != PREFLIGHT[city] or output.exists():
        raise ValueError('Exact original preflight and an unused backup readiness path required')
    original = json.loads(source.read_bytes())
    started = datetime.now(timezone.utc).isoformat()
    commit = revision()
    cap_hashes = {p: sha256(ROOT / p) for p in train.code_paths()}
    if cap_hashes != original['source_code_sha256']:
        raise ValueError('Native gap60 training dependencies differ from the original preflight')
    with cost.cpu_slot():
        data, rule, binding = train.inputs(city, Path(original['population_manifest']),
            Path(original['cost_run']), Path(original['cost_terminal']), LAYOUT)
        policy = train.MicrobatchPolicy()
        capacity = train.capacity_audit(data, rule, policy)
    with np.load(Path(original['cost_run']) / 'train_layout_costs.npz', allow_pickle=False) as archive:
        supports = archive['rq_tuples']
        count = int(np.count_nonzero(supports[:, cost.VARIANTS.index('rule_gap0s')]
                                   != supports[:, cost.VARIANTS.index(LAYOUT)]))
    summary = dict(**binding, capacity=capacity, rule=asdict(rule), rows=len(data),
                  microbatch_policy=asdict(policy), changed_tuple_counts_vs_gap0=count)
    evidence = data.source['evidence']
    if (any(original[k] != v for k, v in summary.items())
            or any(original['source_sha256'].get(k) != v for k, v in evidence.hashes.items())
            or any(sha256(ROOT / p) != digest for p, digest in cap_hashes.items())):
        raise ValueError('Backup capacity, rule or training evidence differs from the original real inputs')
    evidence.check(source, PREFLIGHT[city])
    evidence.recheck()
    dump_json(output, dict(kind='stage3_e5_gap60_backup_readiness', status='passed', city=city,
        seed=42, split='train', gpu_hours=0, actual_optimizer_updates=0, test_dispatch_allowed=False,
        git_revision=commit, primary_preflight_sha256=PREFLIGHT[city], started_utc=started,
        source_sha256=evidence.hashes, finished_utc=datetime.now(timezone.utc).isoformat(), **summary))
    print(f'{sha256(output)} {output}', flush=True)


if __name__ == '__main__':
    main()
