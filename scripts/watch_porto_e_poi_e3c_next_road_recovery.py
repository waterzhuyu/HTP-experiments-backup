#!/usr/bin/env python3
"""Recover the Porto E3-c next-road POI VAL after a certified pre-CUDA refusal."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from stage_porto_e_poi_e3c_backup import (
    CORPUS, CORPUS_SHA, PREFIX, SOURCES, checked, source,
)
from watch_e2_chengdu_raw import call, exists
from watch_porto_e_poi_e3c import EVAL, GUARD, INFER, common, paths
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import CPU, GpuUnavailable, digest, read_expected, run_owned


TASK = 'next_road'
ARM = 'poi'
HOSTS = (PRIMARY, BACKUP)
OLD = paths(TASK, ARM, PRIMARY)[0]
OLD_SHA = 'b966499c9a1cb175aff724499f3e888bf7c162ca17fe7211160d2cd91f20a3d0'
EXPECTED = dict(city='porto', task=TASK, arm=ARM, variant='E3-c', seed=42,
                requested=2422, corpus_sha256=CORPUS_SHA, test_dispatch_allowed=False)


def pre_cuda_refusal(host, directory):
    manifest = directory + '/run.json'
    if not exists(host, manifest):
        return False
    record = json.loads(call(host, 'cat', manifest))
    error = record.get('error', '').splitlines()
    return (record.get('status') == 'failed' and record.get('gpu_hours') == 0
            and record.get('completed_samples', 0) == 0
            and record.get('sft_sha256') == SOURCES[ARM][0]
            and record.get('terminal_sha256') == SOURCES[ARM][1]
            and bool(error) and error[-1].startswith((
                'RuntimeError: Real argv reserves GPU:',
                'RuntimeError: GPU no longer idle; refusing CUDA allocation:',
            ))
            and call(host, 'find', directory, '-type', 'f', '-printf', '%f\\n') == 'run.json')


def check_inputs():
    if digest(BACKUP, OLD + '/run.json') != OLD_SHA or not pre_cuda_refusal(BACKUP, OLD):
        raise ValueError('Expected the original zero-output Porto POI attempt2 refusal')
    checked(ARM)
    sft, terminal, _ = source(ARM)
    for host in HOSTS:
        if (digest(host, sft + '/run.json'), digest(host, terminal)) != SOURCES[ARM][:2]:
            raise ValueError(f'{host}: expected the exact original trained POI adapter')
    return sft, terminal


def infer(sft, terminal):
    attempt = 3
    while True:
        tag = f'{PREFIX}_next_road_poi_seed42_val_recovery_attempt{attempt}'
        output = f'artifacts/inference/{tag}'
        known = [host for host in HOSTS if exists(host, output)]
        if known:
            if len(known) != 1:
                raise RuntimeError(f'Cannot select between two owners of {output}')
            host = known[0]
            record = json.loads(call(host, 'cat', output + '/run.json'))
            if record.get('status') == 'completed':
                read_expected(host, output + '/run.json', **EXPECTED, status='completed',
                              operation='infer', completed_samples=2422)
                return host, output
            if not pre_cuda_refusal(host, output):
                raise RuntimeError(f'Inspect the authoritative attempt {host}:{output}')
            attempt += 1
            continue
        try:
            available = {host: status(host)['idle'] for host in HOSTS}
            for host in HOSTS:
                for gpu in available[host]:
                    guarded = ['bash', '-c', GUARD, 'bash', str(gpu)]
                    args = ['bash', '-c', INFER, 'bash', str(gpu), f'artifacts/logs/{tag}.log',
                            EVAL, *common(TASK, ARM), '--operation', 'infer', '--gpu', str(gpu),
                            '--output', output, '--sft-run', sft, '--sft-sha256', SOURCES[ARM][0],
                            '--terminal', terminal, '--terminal-sha256', SOURCES[ARM][1]]
                    try:
                        run_owned(host, tag, guarded + args, gpu=gpu)
                    except GpuUnavailable as error:
                        print(error, flush=True)
                        continue
                    except RuntimeError:
                        if not pre_cuda_refusal(host, output):
                            raise
                        print(f'{host}:{output} retained the zero-output GPU refusal', flush=True)
                        break
                    read_expected(host, output + '/run.json', **EXPECTED, status='completed',
                                  operation='infer', completed_samples=2422)
                    return host, output
                if exists(host, output):
                    break
        except (OSError, subprocess.SubprocessError) as error:
            print(f'GPU dispatch observation interrupted: {error}', flush=True)
        time.sleep(45)


def score(host, prediction):
    directory = f'artifacts/diagnostics/{Path(prediction).name}_scored'
    if not exists(PRIMARY, directory):
        if host == BACKUP:
            transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
            receipt = json.loads(subprocess.check_output([
                sys.executable, str(transfer), '--protocol', 'poi', '--inference-run', prediction
            ], text=True))
            if (receipt['status'], receipt['variant'], receipt['task'], receipt['arm']) != (
                    'verified', 'E3-c', TASK, ARM):
                raise ValueError('Only the complete, recovered Porto POI predictions may be imported')
        run_owned(PRIMARY, Path(directory).name, [*CPU, '-m', EVAL, *common(TASK, ARM),
            '--operation', 'score', '--predictions', prediction,
            '--predictions-sha256', digest(PRIMARY, prediction + '/run.json'), '--output', directory])
    read_expected(PRIMARY, directory + '/run.json', **EXPECTED, operation='score', status='completed')
    return directory


def compare(recovered):
    scores = {(TASK, ARM): recovered}
    for task, arm in (('next_road', 'masked'), ('given_route', 'masked'), ('given_route', 'poi')):
        candidates = {paths(task, arm, host)[1] for host in HOSTS}
        while True:
            matches = []
            for candidate in sorted(candidates):
                manifest = candidate + '/run.json'
                if not exists(PRIMARY, manifest):
                    continue
                record = json.loads(call(PRIMARY, 'cat', manifest))
                if record.get('status') == 'failed':
                    raise RuntimeError(f'Inspect the failed matched score: {candidate}')
                if record.get('status') == 'completed':
                    read_expected(PRIMARY, manifest, **(EXPECTED | dict(task=task, arm=arm)),
                                  operation='score', status='completed')
                    matches.append(candidate)
            if matches:
                if len(matches) != 1:
                    raise RuntimeError(f'Cannot select among multiple matched scores: {matches}')
                scores[task, arm] = matches[0]
                break
            time.sleep(45)
    args = []
    for (task, arm), directory in scores.items():
        flag = f'--{"route" if task == "given_route" else "next"}-{arm}'
        args.extend((flag, directory, flag + '-sha256', digest(PRIMARY, directory + '/run.json')))
    output = f'artifacts/diagnostics/{PREFIX}_e3c_comparison_seed42_20261122_recovery_attempt2.json'
    if not exists(PRIMARY, output):
        run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e_poi_pilot10_compare',
            '--corpus', CORPUS, '--corpus-sha256', CORPUS_SHA, *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city='porto', seed=42, test_dispatch_allowed=False)
    print(f'{output} {digest(PRIMARY, output)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    options = parser.parse_args()
    sft, terminal = check_inputs()
    print('Original Porto E3-c POI adapter verified on both hosts. Prior zero-output attempt retained.',
          flush=True)
    if not options.check:
        compare(score(*infer(sft, terminal)))


if __name__ == '__main__':
    main()
