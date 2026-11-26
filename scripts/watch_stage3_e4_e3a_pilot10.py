#!/usr/bin/env python3
"""Run the three E4 E3-a students per city through the frozen four-task comparison."""

import argparse
from functools import lru_cache, partial
import json
from pathlib import Path
import re
import subprocess
import sys

from watch_e2_chengdu_raw import call, exists, observe
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned

LAUNCHER = 'scripts/run_stage3_e4_e3a_pilot10.sh'
ARMS = ('baseline', 'distill', 'distill_weak')
CITIES = ('chengdu', 'porto')
COUNTS = {'chengdu': (51653, 1315307), 'porto': (51377, 2266141)}
FEATURES = {
    'chengdu': 'artifacts/diagnostics/stage3_chengdu_e4_pilot10_start_features_e3a_seed42_20261122_attempt1',
    'porto': 'artifacts/diagnostics/stage3_porto_e4_pilot10_start_features_4090s_from_3090s_cpu_seed42_20261122_attempt1',
}


def stem(city):
    return f'stage3_{city}_e4_pilot10_e3a'


def attempt_for(host):
    return f'{host}_workflow_attempt1'


def packet(city):
    return f'artifacts/stage3_tasks/{stem(city)}_train_packet_seed42_20261122_attempt1'


def release_path(city):
    return f'artifacts/checks/stage3_{city}_e4_e3a_start_alignment_release_seed42_20261122_attempt1.json'


def command(city, arm, phase, host, gpu):
    args = ['bash', LAUNCHER, phase, city, arm, attempt_for(host), str(gpu)]
    if arm != 'baseline':
        args.append(FEATURES[city])
    return args


@lru_cache(maxsize=2)
def feature_hosts(city):
    trips, roads = COUNTS[city]
    release = read_expected(PRIMARY, release_path(city), kind=f'stage3_{city}_e4_e3a_start_alignment',
                            status='passed', phase='release', city=city, variant='E3-a', split='train',
                            seed=42, test_dispatch_allowed=False, train_trips=trips,
                            road_occurrences=roads, planned_student_updates=6382)
    key = f'{FEATURES[city]}/run.json'
    if (digest(PRIMARY, key) != release['features_sha256']
            or digest(PRIMARY, f'{packet(city)}/run.json') != release['packet_sha256']):
        raise ValueError(f'{city} START release differs from the registered student data')
    hosts = (PRIMARY,)
    if city == 'porto':
        if digest(BACKUP, key) != release['features_sha256']:
            raise ValueError('Porto released features differ on the backup host')
        hosts = HOSTS
    return hosts


@lru_cache(maxsize=1)
def verified_chengdu_backup():
    city = 'chengdu'
    features = FEATURES[city]
    receipt = 'artifacts/checks/stage3_chengdu_e4_e3a_start_alignment_backup_release_seed42_20261122_attempt1.json'
    if not exists(BACKUP, receipt):
        helper = Path(__file__).with_name('transfer_stage3_e4_features.py')
        subprocess.run([sys.executable, str(helper), '--city', city, '--features', features,
                        '--release', release_path(city), '--receipt', receipt], check=True)
    features_sha = digest(PRIMARY, f'{features}/run.json')
    read_expected(BACKUP, receipt, kind='stage3_chengdu_e4_e3a_start_alignment',
                  status='passed', phase='release', city=city, variant='E3-a', split='train',
                  seed=42, test_dispatch_allowed=False, train_trips=51653, road_occurrences=1315307,
                  planned_student_updates=6382, features_sha256=features_sha,
                  packet_sha256=digest(PRIMARY, f'{packet(city)}/run.json'))
    if digest(BACKUP, f'{features}/run.json') != features_sha:
        raise ValueError('Certified backup features differ from Chengdu START release')
    print(f'{BACKUP} Chengdu E4 release checks passed, {digest(BACKUP, receipt)}', flush=True)
    return HOSTS


def allowed(city, arm):
    if arm == 'baseline':
        return HOSTS
    if not exists(PRIMARY, release_path(city)):
        return ()
    hosts = feature_hosts(city)
    if city == 'chengdu':
        try:
            return verified_chengdu_backup()
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
            print(f'Chengdu E4 backup release verification incomplete: {error}', flush=True)
    return hosts


def check(adopted):
    if digest(PRIMARY, LAUNCHER) != digest(BACKUP, LAUNCHER):
        raise ValueError('E4 phase launcher differs between hosts')
    for city in CITIES:
        for file in (f'{packet(city)}/run.json',
                     f'artifacts/checks/{stem(city)}_val_preflight_seed42_20261122_attempt2/run.json'):
            if digest(PRIMARY, file) != digest(BACKUP, file):
                raise ValueError(f'Student input manifests differ: {file}')
        feature_candidates = allowed(city, 'distill')
        if not feature_candidates:
            print(f'{city}: formal START release still pending', flush=True)
        for arm in ARMS:
            if (city, arm) in adopted:
                continue
            for host in HOSTS if arm == 'baseline' else feature_candidates:
                print(f'{host} {call(host, *command(city, arm, "check", host, 0))}', flush=True)


TRAIN_OWNER = r"""
from pathlib import Path
import sys

pid, tick, donefile, *expected = sys.argv[1:]
process = Path('/proc') / pid
try:
    fields = (process / 'stat').read_text().rsplit(')', 1)[1].split()
    argv = (process / 'cmdline').read_bytes().decode().split(chr(0))[:-1]
except FileNotFoundError:
    fields, argv = [], []
if fields and fields[0] != 'Z' and fields[19] == tick and argv[-len(expected):] == expected:
    print('live')
elif Path(donefile).is_file() and Path(donefile).read_text().strip() == '0':
    print('completed')
else:
    raise ValueError('No matching E4 training launcher or successful exit receipt')
"""


def training_terminal(city, arm, host):
    name = f'{stem(city)}_{arm}_seed42_20261122_{attempt_for(host)}'
    source = f'artifacts/runs/{city}/{name}_student/run.json'
    read_expected(host, f'artifacts/checks/{name}_student_terminal.json',
                  kind='stage3_e4_pilot10_e3a_student_sft_terminal', source_run_sha256=digest(host, source),
                  status='passed', city=city, arm=arm, variant='E3-a', seed=42,
                  test_dispatch_allowed=False, type_evaluation_allowed=False)
    return host


def wait_training(city, arm, host, job):
    if observe(host, job) != 0:
        raise RuntimeError(f'{host} adopted {city}/{arm} exited unsuccessfully; see {job[2]}')
    return training_terminal(city, arm, host)


def adopt_training(entries):
    adopted = {}
    for city, arm, host, gpu, pid, tick, log in entries:
        key = city, arm
        if (city not in CITIES or arm not in ARMS or host not in HOSTS or key in adopted
                or not all(re.fullmatch(r'[0-9]+', value) for value in (gpu, pid, tick))):
            raise ValueError(f'Invalid E4 training adoption for {key}')
        tag = f'{stem(city)}_{arm}_seed42_20261122_{attempt_for(host)}_train'
        if not re.fullmatch(rf'artifacts/logs/{tag}\.launcher\.[A-Za-z0-9]{{8}}\.log', log):
            raise ValueError(f'Wrong launcher log for {key}')
        donefile = log + '.exit'
        lock = f'artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock'
        argv = ['bash', donefile, 'flock', '-n', '-E', '75', lock, *command(city, arm, 'train', host, gpu)]
        state = call(host, 'python3', '-c', TRAIN_OWNER, pid, tick, donefile, *argv)
        if state == 'completed':
            training_terminal(city, arm, host)
        print(f'Adopting {host} GPU {gpu} {city}/{arm}, launcher {pid}/{tick}, {state}', flush=True)
        adopted[key] = host, int(gpu), partial(wait_training, city, arm, host, (pid, tick, log, donefile))
    return adopted


def execute(city, arm, phase, host, gpu):
    attempt = attempt_for(host)
    name = f'{stem(city)}_{arm}_seed42_20261122_{attempt}'
    step = 'train' if phase == 'sft' else 'infer'
    print(f'{host} GPU {gpu} {city}/{arm} {step}', flush=True)
    run_owned(host, f'{name}_{step}', command(city, arm, step, host, gpu), gpu=gpu)
    scope = dict(city=city, arm=arm, variant='E3-a', seed=42, test_dispatch_allowed=False,
                 type_evaluation_allowed=False)
    if phase == 'sft':
        return training_terminal(city, arm, host)
    path = f'artifacts/inference/{name}_val'
    read_expected(host, f'{path}/run.json', status='completed', operation='infer', split='validation', **scope)
    return path


def compare(city, completed):
    args = []
    for (_, arm), (host, path) in completed.items():
        attempt = attempt_for(host)
        if host == BACKUP:
            tool = Path(__file__).with_name('transfer_stage2_portable_val.py')
            receipt = json.loads(subprocess.check_output([sys.executable, str(tool), '--protocol', 'e4-e3a',
                                                           '--inference-run', path], text=True))
            if (receipt['status'], receipt['city'], receipt['arm'], receipt['inference']) != ('verified', city, arm, path):
                raise ValueError('Unexpected E4 transfer receipt')
        name = f'{stem(city)}_{arm}_seed42_20261122_{attempt}'
        scored = f'artifacts/diagnostics/{name}_val_scored'
        run_owned(PRIMARY, f'{name}_score', ['nice', '-n', '10', 'ionice', '-c', '3',
                  'bash', LAUNCHER, 'score', city, arm, attempt])
        read_expected(PRIMARY, f'{scored}/run.json', status='completed', arm=arm, city=city, variant='E3-a',
                      operation='score', test_dispatch_allowed=False, type_evaluation_allowed=False)
        flag = '--' + arm.replace('_', '-')
        args += [flag, scored, f'{flag}-sha256', digest(PRIMARY, f'{scored}/run.json')]
    output = f'artifacts/diagnostics/{stem(city)}_comparison_seed42_20261122_workflow_attempt1.json'
    run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e4_pilot10_e3a_compare',
                                         *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city=city, variant='E3-a', test_dispatch_allowed=False)
    print(f'{city}: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--adopt-training', action='append', nargs=7, default=[],
                        metavar=('CITY', 'ARM', 'HOST', 'GPU', 'PID', 'START_TICK', 'LOG'))
    args = parser.parse_args()
    adopted = adopt_training(args.adopt_training)
    check(adopted)
    if not args.check:
        monitor({city: [(city, arm) for arm in ARMS] for city in CITIES},
                execute, compare, 'E4', eligible_hosts=allowed, adopted_training=adopted)


if __name__ == '__main__':
    main()
