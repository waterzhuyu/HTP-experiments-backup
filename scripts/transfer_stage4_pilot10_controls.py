#!/usr/bin/env python3
"""Stage the sealed E3-a H4 controls and verify both real input packets on 3090s."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from transfer_stage2_portable_val import REMOTE_CHECKS, remote
from watch_e2_porto_west_raw_east import inventory, transfer
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned
from watch_e2_chengdu_raw import call, exists


CITIES = ('chengdu', 'porto')
CONTROLS = ('continuous', 'random_backbone', 'pretrained_backbone', 'random_tokens', 'projected_tokens')
SUFFIX = 'seed42_20261122_attempt1'
READY = 'artifacts/checks/stage4_e3a_pilot10_controls_3090s_ready_20261122_attempt1.json'
SOURCES = {
    'chengdu': (
        '82cfa38923344f52d0ba0297f5e00dcdc969b9eb9fe2303cce67d951e6814567',
        'f0701edce9d36dce09fb46a92db8e85da7539b9e01a96e9db143fb804546a8ca',
        '94c2ca0e7a72b4982f2245c3d3be69afd2a65795dbf105c1203a23c4a6a1b915',
    ),
    'porto': (
        '4d206f0d55f0e120569d42983b59925fc0af2f06a00690690c65bbf1ebf2b0a9',
        '630900d31ddcb4609c23ec10d5ad9010e573dfecc662c9791744a7a86511f40c',
        '24f18c0487ce69bc08ac75b6c6bde50115cd0487cb01aa0ef9d1e09db0f852ab',
    ),
}
PLAN = REMOTE_CHECKS + r"""
binding, binding_sha, backbone, backbone_sha, token, token_sha = sys.argv[1:]
files = {binding: binding_sha, backbone: backbone_sha, token: token_sha}
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Primary H4 source proof changed: ' + name)
continuous = json.loads(regular(binding).read_bytes())
initial = json.loads(regular(token).read_bytes())
if initial['row_file'] != 'initial_rows.npz':
    raise ValueError('Unexpected H4 initialization tensor inventory')
files[str(Path(token).parent / initial['row_file'])] = initial['row_sha256']
for source in ('plan', 'features'):
    folder = Path(continuous[source])
    relative = folder.relative_to(root)
    files[str(relative / 'run.json')] = continuous[source + '_sha256']
    files.update({str(Path(path).relative_to(root)): sha for path, sha in continuous['source_sha256'].items()
                  if Path(path).is_relative_to(folder) and Path(path).suffix == '.npy'})
for name, sha in files.items():
    if digest(regular(name)) != sha:
        raise ValueError('Primary H4 payload differs: ' + name)
print(json.dumps(dict(files=files)))
"""
MISSING = REMOTE_CHECKS + r"""
files = json.loads(sys.argv[1])['files']
missing = {}
for name, sha in files.items():
    if not (root / name).exists():
        missing[name] = sha
    elif digest(regular(name)) != sha:
        raise ValueError('Backup already has different H4 bytes: ' + name)
print(json.dumps(dict(files=missing)))
"""
CHECK_TOKENS = r"""
import json
from pathlib import Path
import sys

import torch

from htp_reproduction.stage4_pilot10_joint_sft_run import bind_token_initialization, vocab_and_base
from htp_reproduction.stage4_pilot10_train_stream import JointTrainPacket

torch.set_num_threads(1)
folder, sha, path, packet_sha = sys.argv[1:]
packet = JointTrainPacket(Path(path), packet_sha)
_, vocabulary, _ = vocab_and_base(packet)
random, (ids, random_rows) = bind_token_initialization(Path(folder), sha, 'random', packet, vocabulary)
projected, (same_ids, projected_rows) = bind_token_initialization(Path(folder), sha, 'projected', packet, vocabulary)
if ids != same_ids or len(ids) != 480 or torch.equal(random_rows, projected_rows):
    raise ValueError('Expected the same 480 target rows with distinct values')
packet.evidence.recheck()
print(json.dumps(dict(rows=len(ids), width=random_rows.shape[1], random=random, projected=projected)))
"""


def path(city, part):
    return f'artifacts/checks/stage4_{city}_e3a_pilot10_{part}_{SUFFIX}'


def sources(city):
    return (path(city, 'continuous_binding_readback') + '.json',
            path(city, 'backbone_initialization_preflight') + '/run.json',
            path(city, 'token_initialization') + '/run.json')


def stage(city):
    args = [x for pair in zip(sources(city), SOURCES[city]) for x in pair]
    plan = inventory(PRIMARY, PLAN, *args)
    missing = inventory(BACKUP, MISSING, json.dumps(plan))
    transfer(PRIMARY, BACKUP, missing)
    print(f'{city}: authenticated {len(plan["files"])} inputs, copied {len(missing["files"])}', flush=True)


def checked_cpu(module, output, *command):
    receipt = output if output.endswith('.json') else output + '/run.json'
    if not exists(BACKUP, output):
        run_owned(BACKUP, Path(output).stem, [*CPU, '-m', f'htp_reproduction.{module}', *command, '--output', output])
    return receipt


def verify(city):
    binding, backbone, token = sources(city)
    c = read_expected(BACKUP, binding, status='passed', city=city, variant='E3-a')
    b = read_expected(BACKUP, backbone, status='completed', city=city, variant='E3-a')
    local_continuous = checked_cpu('verify_stage4_pilot10_continuous_inputs',
        path(city, 'continuous_3090s_integrity') + '.json', '--plan', c['plan'],
        '--plan-sha256', c['plan_sha256'], '--features', c['features'], '--features-sha256', c['features_sha256'])
    local = read_expected(BACKUP, local_continuous, status='passed', city=city, variant='E3-a',
                          plan_sha256=c['plan_sha256'], features_sha256=c['features_sha256'])
    if local['splits'] != c['splits'] or local['validation_labels_read'] is not False:
        raise ValueError('Backup continuous supports differ from the primary experiment')
    token_args = [*CPU, '-c', CHECK_TOKENS, str(Path(token).parent),
                  SOURCES[city][2], b['packet'], b['packet_sha256']]
    token_receipt = json.loads(remote(BACKUP, token_args, capture_output=True, text=True, timeout=180).stdout)
    local_backbone = checked_cpu('stage4_pilot10_backbone_preflight',
        path(city, 'backbone_3090s_integrity'), '--packet', b['packet'], '--packet-sha256', b['packet_sha256'])
    fit = read_expected(BACKUP, local_backbone, status='completed', city=city, variant='E3-a',
                        packet_sha256=b['packet_sha256'], random_reconstruction_bitwise_identical=True,
                        initial_adapter_bitwise_identical=True, validation_rows_read=0, optimizer_steps=0)
    for scheme in ('random', 'pretrained'):
        for field in ('recipe', 'model', 'total_parameters', 'adapter_sha256', 'probe_logits_shape'):
            if fit['arms'][scheme][field] != b['arms'][scheme][field]:
                raise ValueError(f'{city} backup {scheme} differs from the original {field}')
    for arm in CONTROLS:
        result = call(BACKUP, 'bash', 'scripts/run_stage4_pilot10_arm_4090s.sh', '--check', city,
                      'E3-a', 'joint_1_1', '0', '20261122_3090s_workflow_attempt1', arm)
        print(f'{BACKUP} {result.splitlines()[0]}', flush=True)
    return dict(continuous=local_continuous, continuous_sha256=digest(BACKUP, local_continuous),
                backbone=local_backbone, backbone_sha256=digest(BACKUP, local_backbone),
                token=token_receipt, controls=list(CONTROLS), primary_source_sha256=list(SOURCES[city]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-only', action='store_true')
    args = p.parse_args()
    for city in CITIES:
        stage(city)
    if args.stage_only:
        return
    if exists(BACKUP, READY):
        raise FileExistsError(READY)
    with ThreadPoolExecutor(max_workers=2) as workers:
        cities = dict(zip(CITIES, workers.map(verify, CITIES)))
    record = dict(status='passed', variant='E3-a', cities=cities, seed=42, gpu_hours=0,
                  test_dispatch_allowed=False, revision=call(BACKUP, 'git', 'rev-parse', 'HEAD'))
    call(BACKUP, 'python3', '-c', 'from pathlib import Path; import sys; '
         'p = Path(sys.argv[1]); p.open("x").write(sys.argv[2]+"\\n")', READY, json.dumps(record))
    print(f'{BACKUP} control readiness {digest(BACKUP, READY)} {READY}', flush=True)


if __name__ == '__main__':
    main()
