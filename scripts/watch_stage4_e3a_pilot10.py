#!/usr/bin/env python3
"""Schedule the E3-a H4 arms and authenticated CPU comparisons."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from transfer_stage4_pilot10_controls import CONTROLS, READY
from watch_e2_chengdu_raw import call, exists
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned

LAUNCHER = 'scripts/run_stage4_pilot10_arm_4090s.sh'
SCORER = 'scripts/score_stage4_pilot10_val_cpu.sh'
CITIES = ('chengdu', 'porto')
ARMS = ('g_only', 'u_only', 'joint_1_1', 'joint_2_1', 'joint_1_2')
OLD = {'chengdu': 'u_only', 'porto': 'g_only'}
ATTEMPT = '20261122_workflow_attempt1'
EXISTING = '20261122_3090s_attempt1'
JOINT = 'joint_1_1'
COMPARISONS = {
    'joint': 'h4_compare',
    'continuous': 'continuous_compare',
    'backbone': 'backbone_init_compare',
    'tokens': 'token_init_compare',
}


def attempt_for(host):
    return f'20261122_{host}_workflow_attempt1'


def stem(city, arm, control, attempt):
    suffix = f'_{control}' if control != 'default' else ''
    return f'stage4_{city}_e3a_pilot10_{arm}{suffix}_{attempt}'


def inputs():
    return {
        (city, 'joint'): [(city, arm, 'default') for arm in ARMS if arm != OLD[city]]
        for city in CITIES
    } | {
        (city, name): [(city, JOINT, control) for control in controls]
        for city in CITIES for name, controls in {
            'continuous': ('default', 'continuous'),
            'backbone': ('random_backbone', 'pretrained_backbone'),
            'tokens': ('random_tokens', 'projected_tokens'),
        }.items()
    }


def require_backup_controls():
    receipt = read_expected(BACKUP, READY, status='passed', variant='E3-a', seed=42, test_dispatch_allowed=False)
    for city in CITIES:
        row = receipt['cities'][city]
        if row['controls'] != list(CONTROLS) or row['token']['rows'] != 480:
            raise ValueError(f'Incomplete Stage 4 control readiness for {city}')
        for term in ('continuous', 'backbone'):
            if digest(BACKUP, row[term]) != row[f'{term}_sha256']:
                raise ValueError(f'{city} Stage 4 {term} verification bytes changed')


def preflight(groups):
    require_backup_controls()
    keys = dict.fromkeys(key for group in groups.values() for key in group)
    for city, arm, control in keys:
        for host in HOSTS:
            result = call(host, 'bash', LAUNCHER, '--check', city, 'E3-a', arm, '0', attempt_for(host), control)
            print(f'{host} {result.splitlines()[0]}', flush=True)
    for city in CITIES:
        # Authenticated 3090s runs started before this queue. Never duplicate them.
        prior = stem(city, OLD[city], 'default', EXISTING)
        read_expected(BACKUP, f'artifacts/runs/{city}/{prior}_sft/run.json',
                      city=city, arm=OLD[city], variant='E3-a', seed=42, test_dispatch_allowed=False)


def execute(city, arm, control, phase, host, gpu):
    attempt = attempt_for(host)
    tag = stem(city, arm, control, attempt)
    print(f'{host} GPU {gpu} {city}/{arm}/{control} {phase}', flush=True)
    run_owned(host, f'{tag}_{phase}', ['bash', LAUNCHER, f'--{phase}-only', city,
                                     'E3-a', arm, str(gpu), attempt, control], gpu=gpu)
    scope = dict(city=city, arm=arm, variant='E3-a', seed=42, test_dispatch_allowed=False)
    if phase == 'sft':
        read_expected(host, f'artifacts/checks/{tag}_sft_terminal.json', status='passed', **scope)
        return host
    inference = f'artifacts/inference/{tag}_val'
    read_expected(host, f'{inference}/run.json', status='completed', split='validation', **scope)
    return inference


def pair_paths(tag):
    gen = f'artifacts/diagnostics/{tag}_val_g_score/run.json'
    understand = f'artifacts/diagnostics/{tag}_val_u_score.json'
    return [gen, digest(PRIMARY, gen), understand, digest(PRIMARY, understand)]


def scored(host, inference, mode):
    tag = Path(inference).name.removesuffix('_val')
    command = ['bash', SCORER, inference]
    if host == BACKUP:
        transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
        receipt = json.loads(subprocess.check_output([sys.executable, str(transfer),
                              '--protocol', 'h4', '--inference-run', inference], text=True))
        if (receipt['status'], receipt['inference'], receipt['variant']) != ('verified', inference, 'E3-a'):
            raise ValueError('Unexpected H4 prediction transfer receipt')
    run_owned(PRIMARY, f'{tag}_{mode}_cpu', ['flock', f'artifacts/gpu_locks/{tag}_cpu_scoring.lock', *command])
    return pair_paths(tag)


def prior_paths(city):
    prior = stem(city, OLD[city], 'default', EXISTING)
    gen, understand = (f'artifacts/diagnostics/{prior}_val_g_score/run.json',
                       f'artifacts/diagnostics/{prior}_val_u_score.json')
    print(f'{city} joint comparison waiting for the earlier {OLD[city]} validation', flush=True)
    while not all(exists(PRIMARY, file) for file in (gen, understand)):
        time.sleep(45)
    while True:
        g, u = (json.loads(call(PRIMARY, 'cat', file)) for file in (gen, understand))
        if any(row['status'] == 'failed' for row in (g, u)):
            raise RuntimeError(f'{city} earlier {OLD[city]} score failed')
        if g['status'] == u['status'] == 'completed':
            if (g['inference_sha256'] != u['inference_sha256']
                    or any(row.get('test_dispatch_allowed') is not False for row in (g, u))):
                raise ValueError(f'{city} earlier {OLD[city]} scoring pair differs')
            return pair_paths(prior)
        time.sleep(45)


def compare(group, completed):
    city, name = group
    pairs = {}
    for (_, arm, control), (host, inference) in completed.items():
        pairs[control if control != 'default' else arm] = scored(host, inference, name)
    if name == 'joint':
        pairs[OLD[city]] = prior_paths(city)
        ordered = [('pair', pairs[arm]) for arm in ARMS]
    elif name == 'continuous':
        ordered = [('discrete', pairs[JOINT]), ('continuous', pairs['continuous'])]
    elif name == 'backbone':
        ordered = [(mode, pairs[f'{mode}_backbone']) for mode in ('random', 'pretrained')]
    else:
        ordered = [(mode, pairs[f'{mode}_tokens']) for mode in ('random', 'projected')]
    args = [item for flag, paths in ordered for item in [f'--{flag}', *paths]]
    output = f'artifacts/diagnostics/stage4_{city}_e3a_pilot10_{name}_comparison_seed42_{ATTEMPT}.json'
    run_owned(PRIMARY, Path(output).stem, [*CPU, '-m',
              f'htp_reproduction.stage4_pilot10_{COMPARISONS[name]}', *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city=city, variant='E3-a', test_dispatch_allowed=False)
    print(f'{city}/{name} comparison: {output}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    groups = inputs()
    preflight(groups)
    if not args.check:
        monitor(groups, execute, compare, 'H4')


if __name__ == '__main__':
    main()
