#!/usr/bin/env python3
"""Dispatch the four formal Porto E3-a POI arms and compare paired VAL scores."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from watch_e2_chengdu_raw import call
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned

LAUNCHER = 'scripts/run_stage3_e_poi_e3a_pilot10.sh'
STEM = 'stage3_porto_e_poi_pilot10_e3a'
ATTEMPT = 'workflow_attempt1'
TASK_FLAGS = {'given_route': 'route', 'next_road': 'next'}
SUPPORT = {'given_route': 2422, 'next_road': 2364}
KEYS = [(task, arm) for task in TASK_FLAGS for arm in ('masked', 'poi')]


def attempt_for(host):
    return f'{host}_{ATTEMPT}'


def preflight():
    if digest(PRIMARY, LAUNCHER) != digest(BACKUP, LAUNCHER):
        raise ValueError('Both hosts must run identical E-POI launchers')
    for task, arm in KEYS:
        receipts = [call(host, 'bash', LAUNCHER, 'check', task, arm, attempt_for(host)) for host in HOSTS]
        if receipts[0] != receipts[1]:
            raise ValueError(f'{task}/{arm}: paired corpus, independent verification or prompt preflight differs')
        print(receipts[0], flush=True)


def execute(task, arm, phase, host, gpu):
    attempt = attempt_for(host)
    key = f'{STEM}_{task}_{arm}_seed42_20261122_{attempt}'
    step = 'train' if phase == 'sft' else 'infer'
    print(f'{host} GPU {gpu} {task}/{arm} {step}', flush=True)
    run_owned(host, f'{key}_{step}', ['bash', LAUNCHER, step, task, arm, attempt, str(gpu)], gpu=gpu)
    scope = dict(city='porto', variant='E3-a', seed=42, task=task, arm=arm, test_dispatch_allowed=False)
    if phase == 'sft':
        read_expected(host, f'artifacts/checks/{key}_sft_terminal.json', status='passed', **scope)
        return host
    inference = f'artifacts/inference/{key}_val'
    read_expected(host, f'{inference}/run.json', status='completed', operation='infer',
                  completed_samples=2422, val_support_count=SUPPORT[task], **scope)
    return inference


def compare(_city, completed):
    corpus = f'artifacts/stage3_tasks/{STEM}_pairs_seed42_20261122_attempt1'
    output = f'artifacts/diagnostics/{STEM}_paired_comparison_seed42_20261122_{ATTEMPT}.json'
    args = ['--corpus', corpus, '--corpus-sha256', digest(PRIMARY, f'{corpus}/run.json')]
    for (task, arm), (host, inference) in completed.items():
        if host == BACKUP:
            transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
            receipt = json.loads(subprocess.check_output([sys.executable, str(transfer),
                                 '--protocol', 'poi', '--inference-run', inference], text=True))
            if (receipt['status'], receipt['variant'], receipt['task'], receipt['arm']) != ('verified', 'E3-a', task, arm):
                raise ValueError('Unexpected E-POI transfer receipt')
        attempt = attempt_for(host)
        tag = f'{STEM}_{task}_{arm}_seed42_20261122_{attempt}_val_scored'
        result = f'artifacts/diagnostics/{tag}'
        run_owned(PRIMARY, tag, ['nice', '-n', '10', 'ionice', '-c', '3', 'bash', LAUNCHER, 'score', task, arm, attempt])
        read_expected(PRIMARY, f'{result}/run.json', status='completed', city='porto', variant='E3-a',
                      task=task, arm=arm, val_support_count=SUPPORT[task], test_dispatch_allowed=False)
        flag = f'--{TASK_FLAGS[task]}-{arm}'
        args += [flag, result, flag+'-sha256', digest(PRIMARY, f'{result}/run.json')]
    run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e_poi_pilot10_e3a_compare',
                                         *args, '--output', output])
    record = read_expected(PRIMARY, output, status='completed', city='porto', variant='E3-a',
                           test_dispatch_allowed=False)
    print(f"Porto E-POI paired score {output}: {json.dumps(record['metrics'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    preflight()
    if not args.check:
        monitor({'porto': KEYS}, execute, compare, 'E-POI')


if __name__ == '__main__':
    main()
