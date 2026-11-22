#!/usr/bin/env python3
"""Retry Porto G-only VAL from its already certified 3090s adapter."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from watch_e2_chengdu_raw import call, exists
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned

RUN = 'stage4_porto_e3a_pilot10_g_only_20261122_3090s_attempt1'
ORIGINAL = f'artifacts/inference/{RUN}_val'
FAILED_SHA = '8b5b2e1e57ecd176e8493ad067438d8dcc45ab0029d12000055b7daa82685ce9'
TERMINAL = f'artifacts/checks/{RUN}_sft_terminal.json'
TERMINAL_SHA = '01fda7c738122adf183de7eeb911f58112b9beeea89c766a6ea4e8ada4f4f3a7'
SFT = f'artifacts/runs/porto/{RUN}_sft'
RETRY = f'artifacts/inference/{RUN}_retry1_val'
SCOPE = dict(city='porto', variant='E3-a', arm='g_only', seed=42, test_dispatch_allowed=False)


def checked():
    failed = read_expected(BACKUP, f'{ORIGINAL}/run.json', status='failed', split='validation',
                           gpu_hours=0, kind='stage4_pilot10_val_inference', **SCOPE)
    if (digest(BACKUP, f'{ORIGINAL}/run.json') != FAILED_SHA
            or not failed['error'].rstrip().endswith('RuntimeError: GPU 0 is already claimed by this workspace')):
        raise ValueError('Expected the sealed pre-CUDA workspace reservation failure')
    terminal = read_expected(BACKUP, TERMINAL, status='passed', kind='stage4_pilot10_joint_sft_terminal', **SCOPE)
    fit = read_expected(BACKUP, f'{SFT}/run.json', status='completed', optimizer_steps=1606, **SCOPE)
    if (digest(BACKUP, TERMINAL) != TERMINAL_SHA
            or digest(BACKUP, f'{SFT}/run.json') != terminal['sft_run_sha256']
            or not fit['gpu_hours'] > 0):
        raise ValueError('Preserve the audited training adapter')
    command = failed['command'].copy()
    expected = ['uv','run','--frozen','python','-m','htp_reproduction.stage4_pilot10_val_inference']
    if command[:6] != expected:
        raise ValueError('Failed run was outside the registered H4 VAL entry point')
    args = dict(zip(command[6::2], command[7::2]))
    if (set(args) != {'--gpu', '--train-packet', '--val-packet', '--val-packet-sha256',
                     '--val-preflight', '--val-preflight-sha256', '--terminal', '--terminal-sha256', '--output'}
            or args['--terminal'] != TERMINAL or args['--terminal-sha256'] != TERMINAL_SHA
            or args['--output'] != ORIGINAL or args['--gpu'] != '0'):
        raise ValueError('Failed receipt did not bind the exact inputs or attempt')
    files = call(BACKUP, 'find', ORIGINAL, '-type', 'f', '-printf', '%P\n').splitlines()
    if files != ['run.json'] or exists(BACKUP, RETRY) or exists(PRIMARY, RETRY):
        raise RuntimeError('An actual prediction or recovery attempt already exists')
    args['--output'] = RETRY
    return expected, args


def infer(command, args):
    while True:
        for gpu in status(BACKUP)['idle']:
            args['--gpu'] = str(gpu)
            invocation = [item for flag, val in args.items() for item in (flag, val)]
            env = ['env', f'CUDA_VISIBLE_DEVICES={gpu}', 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
                   'OPENBLAS_NUM_THREADS=2', 'TOKENIZERS_PARALLELISM=false']
            # CUDA admission is checked before creating the new inference directory.
            check = ['uv', 'run', '--frozen', 'python', '-c',
                     'import sys; from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved; '
                     'idle_unreserved(int(sys.argv[1]))', str(gpu)]
            log = shlex.quote(f'artifacts/logs/{Path(RETRY).name}.log')
            launch = ['bash', '-c', f'{shlex.join(check)} && exec "$@" >{log} 2>&1',
                      'h4-retry', *env, *command, *invocation]
            try:
                run_owned(BACKUP, Path(RETRY).name, launch, gpu=gpu)
            except GpuUnavailable as error:
                print(f'{error}; waiting for another GPU', flush=True)
                continue
            read_expected(BACKUP, f'{RETRY}/run.json', status='completed', split='validation',
                          total_requested_predictions=16954, **SCOPE)
            return
        time.sleep(45)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    command, actor = checked()
    print(f'Audited Porto G-only adapter ready for retry: {TERMINAL_SHA}', flush=True)
    if args.check:
        return
    infer(command, actor)
    sender = Path(__file__).with_name('transfer_stage2_portable_val.py')
    sent = json.loads(subprocess.check_output([sys.executable, str(sender), '--protocol', 'h4',
                           '--inference-run', RETRY], text=True))
    if (sent['status'], sent['city'], sent['arm']) != ('verified', 'porto', 'g_only'):
        raise ValueError('Unexpected H4 recovery transfer')
    run_owned(PRIMARY, Path(RETRY).name+'_score', ['bash', 'scripts/score_stage4_pilot10_val_cpu.sh', RETRY, RUN])


if __name__=='__main__':
    main()
