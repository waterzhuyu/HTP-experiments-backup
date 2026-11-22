#!/usr/bin/env python3
"""Run the four paired E3-a E-style arms on idle GPUs and score on 4090s."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned

ARMS = ('neutral', 'style')
LAUNCHER = 'scripts/run_e_style_pilot10_arm_20261122.sh'
COUNTS = {'chengdu': 10420, 'porto': 9688}
ATTEMPT = '20261122_workflow_attempt1'


def name(city):
    return f'stage3_{city}_e_style_pilot10_e3a'


def paths(city):
    key = f'{name(city)}_route_pairs_seed42_20261122_attempt1'
    return (f'artifacts/stage3_tasks/{key}', f'artifacts/checks/{key}_verified.json',
            f'artifacts/diagnostics/stage3_{city}_e_style_pilot10_train_calibration_seed42_20261122_attempt1')


def arm_paths(city, arm, host):
    attempt = f'{host}_{ATTEMPT}'
    stem = f'{name(city)}_{arm}_seed42_{attempt}'
    return attempt, f'artifacts/checks/{stem}_sft_terminal.json', f'artifacts/inference/{stem}_blind_val'


def preflight():
    if digest(PRIMARY, LAUNCHER) != digest(BACKUP, LAUNCHER):
        raise ValueError('Hosts require the same phase launcher')
    for city, count in COUNTS.items():
        corpus, proof, calibration = paths(city)
        for path in (f'{corpus}/run.json', proof):
            if digest(PRIMARY, path) != digest(BACKUP, path):
                raise ValueError(f'Frozen source differs between hosts: {path}')
        read_expected(PRIMARY, f'{calibration}/run.json', status='completed', city=city)
        for arm in ARMS:
            for host in HOSTS:
                match = '20261122_attempt1' if host == PRIMARY else '20261122_3090s_attempt1'
                for step, suffix in (('sft', 'preflight'), ('infer', 'blind_val_preflight')):
                    path = f'artifacts/checks/{name(city)}_{arm}_{suffix}_seed42_{match}/run.json'
                    requirements = dict(arm=arm, status='completed', city=city, variant='E3-a',
                                        test_dispatch_allowed=False)
                    if step == 'infer':
                        requirements['requested'] = count
                    read_expected(host, path, **requirements)
    print('Both hosts passed all 16 recorded arm preflights.', flush=True)


def execute(city, arm, phase, host, gpu):
    attempt, terminal, inference = arm_paths(city, arm, host)
    print(f'{host} GPU {gpu} {city}/{arm} {phase}', flush=True)
    run_owned(host, f'{name(city)}_{arm}_{phase}', ['bash', LAUNCHER, f'--{phase}-only',
              city, arm, '--gpu', str(gpu), attempt, '--variant', 'E3-a'], gpu=gpu)
    if phase == 'sft':
        read_expected(host, terminal, status='passed', city=city, arm=arm, variant='E3-a')
        return host
    inference_record = f'{inference}/run.json'
    read_expected(host, inference_record, status='completed', city=city, arm=arm, variant='E3-a',
                  completed_samples=COUNTS[city], test_dispatch_allowed=False)
    return inference


def score(city, completed):
    corpus, proof, calibration = paths(city)
    output = f'artifacts/diagnostics/{name(city)}_paired_score_seed42_{ATTEMPT}'
    inputs = [('corpus', corpus), ('verification', proof), ('calibration', calibration)]
    for (_, arm), (host, inference) in completed.items():
        if host == BACKUP:
            transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
            receipt = json.loads(subprocess.check_output([sys.executable, str(transfer),
                                 '--protocol', 'style', '--inference-run', inference], text=True))
            if (receipt['status'], receipt['city'], receipt['arm']) != ('verified', city, arm):
                raise ValueError('Unexpected E-style transfer receipt')
        inputs.append((f'{arm}-inference', inference))
    args = []
    for flag, path in inputs:
        key = path if flag == 'verification' else f'{path}/run.json'
        args += [f'--{flag}', path, f'--{flag}-sha256', digest(PRIMARY, key)]
    run_owned(PRIMARY, Path(output).name, [*CPU, '-m', 'htp_reproduction.stage3_e_style_pilot10_score',
                                        '--mode', 'score', '--output', output, *args])
    record = read_expected(PRIMARY, f'{output}/run.json', status='completed', city=city, variant='E3-a')
    print(f"{city} E-style paired score: {record['experiment_gate_passed']} ({output})", flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    preflight()
    if not args.check:
        groups = {city: [(city, arm) for arm in ARMS] for city in COUNTS}
        monitor(groups, execute, score, 'E-style')


if __name__ == '__main__':
    main()
