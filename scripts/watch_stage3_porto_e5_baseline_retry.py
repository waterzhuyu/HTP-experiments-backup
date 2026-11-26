#!/usr/bin/env python3
"""Resume the Porto E5 baseline after a proven pre-CUDA refusal."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from watch_e2_chengdu_raw import RUN, call, exists, observe
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY
from watch_stage2_porto_destination_fallback import status
from watch_stage3_e5_pilot10 import BASELINE, ROAD, baseline_assets, scope, stem
from watch_stage3_equant_pilot10 import digest, read_expected, run_owned

CITY, TASK = 'porto', 'given_route'
REFUSAL_SHA = '0b48ad5c4a0c8d8d27825e56f008eafaa80b3e2b1d1683de60f7a00f2b092647'
REFUSALS = ('RuntimeError: Real argv reserves GPU: ',
            'RuntimeError: GPU no longer idle; refusing CUDA allocation: ')
SCOPE = scope(CITY, ROAD, TASK)


def artifact(host, attempt):
    name = f'{stem(CITY, ROAD, TASK)}_reuse_e3c_math_{host}_seed42_{attempt}'
    return f'artifacts/inference/{name}'


def invocation(phase, host, gpu, attempt):
    fit, terminal = baseline_assets(CITY)
    return ['env', f'E5_BASELINE_HOST={host}', 'bash', BASELINE, phase,
            CITY, TASK, fit, terminal, str(gpu), attempt]


def pre_cuda(host, output):
    row = read_expected(host, output + '/run.json', **SCOPE, kind='stage3_e5_pilot10_val',
                        mode='infer', status='failed', split='validation', gpu_hours=0)
    errors = row['error'].rstrip().splitlines()
    files = call(host, 'find', output, '-mindepth', '1', '-maxdepth', '1', '-printf', '%f\n')
    return (files == 'run.json' and not row.get('completed_samples')
            and bool(errors) and errors[-1].startswith(REFUSALS))


def launch(host, gpu, attempt):
    output = artifact(host, attempt)
    lease = f'artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock'
    job = call(host, 'bash', '-c', RUN, 'bash', Path(output).name + '_infer',
               'flock', '-n', '-E', '75', lease, *invocation('--infer-only', host, gpu, attempt)).splitlines()
    if len(job) != 4:
        raise RuntimeError('Missing detached launcher receipt')
    print(f'{host} GPU {gpu}: {job[0]}/{job[1]} {job[2]}', flush=True)
    result = observe(host, job)
    if result == 0:
        return 'completed'
    if exists(host, output) and pre_cuda(host, output):
        print(f'{host} refused before CUDA; retained {output}', flush=True)
        return 'advance'
    tail = call(host, 'tail', '-n', '1', job[2])
    if not exists(host, output) and ((result == 75 and not tail) or tail.startswith(REFUSALS)):
        return 'waiting'
    raise RuntimeError(f'{host} exited {result}; preserved {job[2]}')


def score(host, attempt):
    output = artifact(host, attempt)
    identity = digest(host, output + '/run.json')
    read_expected(host, output + '/run.json', **SCOPE, status='completed', mode='infer',
                  split='validation', completed_samples=2422, full_unique_coverage=True, max_new_tokens=1024)
    if host == BACKUP:
        tool = Path(__file__).with_name('transfer_stage2_portable_val.py')
        receipt = json.loads(subprocess.check_output([sys.executable, str(tool), '--protocol',
                              'e5-baseline', '--inference-run', output], text=True))
        if (receipt['status'], receipt['city'], receipt['inference_sha256']) != ('verified', CITY, identity):
            raise ValueError('Backup inference does not match the verified transfer')
    name = Path(output).name + '_score'
    run_owned(PRIMARY, name, invocation('--score-only', host, 0, attempt))
    report = f'artifacts/diagnostics/{name}/run.json'
    read_expected(PRIMARY, report, **SCOPE, status='completed', mode='score',
                  split='validation', inference_sha256=identity)
    print(f'Primary score {report}: {digest(PRIMARY, report)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    first = '20261122_workflow_attempt1'
    refused = artifact(BACKUP, first)
    if (digest(BACKUP, refused + '/run.json') != REFUSAL_SHA or not pre_cuda(BACKUP, refused)
            or exists(PRIMARY, artifact(PRIMARY, first)) or digest(PRIMARY, BASELINE) != digest(BACKUP, BASELINE)):
        raise ValueError('Expected only the preserved pre-CUDA refusal and matching launchers')
    ordinal = 2
    last_idle = None
    while True:
        attempt = f'20261122_workflow_attempt{ordinal}'
        for host in HOSTS:
            print(f'{host} {attempt}: {call(host, *invocation("--check", host, 0, attempt))}', flush=True)
        if args.check:
            return
        while True:
            try:
                idle = [(host, gpu) for host in HOSTS for gpu in status(host)['idle']]
            except (OSError, subprocess.SubprocessError):
                time.sleep(45)
                continue
            if idle != last_idle:
                print(f'E5 Porto baseline idle GPUs: {idle}', flush=True)
                last_idle = idle
            advance = False
            for host, gpu in idle:
                state = launch(host, gpu, attempt)
                if state == 'completed':
                    score(host, attempt)
                    return
                if state == 'advance':
                    advance = True
                    break
            if advance:
                ordinal += 1
                break
            time.sleep(45)


if __name__ == '__main__':
    main()
