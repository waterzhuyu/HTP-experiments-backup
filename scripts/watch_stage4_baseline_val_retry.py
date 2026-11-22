#!/usr/bin/env python3
"""Retry a rejected Stage 4 validation with its original certified adapter."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from watch_e2_chengdu_raw import call, exists
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import GpuUnavailable, digest, read_expected, run_owned

@dataclass(frozen=True)
class Baseline:
    city: str
    arm: str
    original_gpu: int
    updates: int
    requests: int
    failed_sha: str
    terminal_sha: str

    @property
    def run(self):
        return f'stage4_{self.city}_e3a_pilot10_{self.arm}_20261122_3090s_attempt1'

    @property
    def original(self):
        return f'artifacts/inference/{self.run}_val'

    @property
    def terminal(self):
        return f'artifacts/checks/{self.run}_sft_terminal.json'

    @property
    def sft(self):
        return f'artifacts/runs/{self.city}/{self.run}_sft'

    @property
    def retry(self):
        return f'artifacts/inference/{self.run}_retry1_val'

    @property
    def scope(self):
        return dict(city=self.city, variant='E3-a', arm=self.arm, seed=42, test_dispatch_allowed=False)


BASELINES = {
    'porto': Baseline('porto', 'g_only', 0, 1606, 16954,
        '8b5b2e1e57ecd176e8493ad067438d8dcc45ab0029d12000055b7daa82685ce9',
        '01fda7c738122adf183de7eeb911f58112b9beeea89c766a6ea4e8ada4f4f3a7'),
    'chengdu': Baseline('chengdu', 'u_only', 1, 1616, 18235,
        'f5bc44fa3a11d1995bff47c3cdb44e56e662346a8f1f85c8b09ee9c452ac3bdd',
        '23a005076952a48efeb5268bfc316c8351ea89f22fbcfb895d2632070839e524'),
}


def checked(baseline):
    failed = read_expected(BACKUP, f'{baseline.original}/run.json', status='failed', split='validation',
                           gpu_hours=0, kind='stage4_pilot10_val_inference', **baseline.scope)
    if (digest(BACKUP, f'{baseline.original}/run.json') != baseline.failed_sha
            or not failed['error'].rstrip().endswith(f'RuntimeError: GPU {baseline.original_gpu} is already claimed by this workspace')):
        raise ValueError('Expected the sealed pre-CUDA workspace reservation failure')
    terminal = read_expected(BACKUP, baseline.terminal, status='passed', kind='stage4_pilot10_joint_sft_terminal', **baseline.scope)
    fit = read_expected(BACKUP, f'{baseline.sft}/run.json', status='completed', optimizer_steps=baseline.updates, **baseline.scope)
    if (digest(BACKUP, baseline.terminal) != baseline.terminal_sha
            or digest(BACKUP, f'{baseline.sft}/run.json') != terminal['sft_run_sha256']
            or not fit['gpu_hours'] > 0):
        raise ValueError('Preserve the audited training adapter')
    command = failed['command'].copy()
    expected = ['uv','run','--frozen','python','-m','htp_reproduction.stage4_pilot10_val_inference']
    if command[:6] != expected:
        raise ValueError('Failed run was outside the registered H4 VAL entry point')
    args = dict(zip(command[6::2], command[7::2]))
    if (set(args) != {'--gpu', '--train-packet', '--val-packet', '--val-packet-sha256',
                     '--val-preflight', '--val-preflight-sha256', '--terminal', '--terminal-sha256', '--output'}
            or args['--terminal'] != baseline.terminal or args['--terminal-sha256'] != baseline.terminal_sha
            or args['--output'] != baseline.original or args['--gpu'] != str(baseline.original_gpu)):
        raise ValueError('Failed receipt did not bind the exact inputs or attempt')
    files = call(BACKUP, 'find', baseline.original, '-type', 'f', '-printf', '%P\n').splitlines()
    if files != ['run.json'] or exists(BACKUP, baseline.retry) or exists(PRIMARY, baseline.retry):
        raise RuntimeError('An actual prediction or recovery attempt already exists')
    args['--output'] = baseline.retry
    return expected, args


def infer(baseline, command, args):
    print(f'Waiting for an idle GPU on {BACKUP}: {baseline.retry}', flush=True)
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
            log = shlex.quote(f'artifacts/logs/{Path(baseline.retry).name}.log')
            launch = ['bash', '-c', f'{shlex.join(check)} && exec "$@" >{log} 2>&1',
                      'h4-retry', *env, *command, *invocation]
            try:
                run_owned(BACKUP, Path(baseline.retry).name, launch, gpu=gpu)
            except GpuUnavailable as error:
                print(f'{error}; waiting for another GPU', flush=True)
                continue
            read_expected(BACKUP, f'{baseline.retry}/run.json', status='completed', split='validation',
                          total_requested_predictions=baseline.requests, **baseline.scope)
            return
        time.sleep(45)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    p.add_argument('--city', choices=BASELINES, required=True)
    args = p.parse_args()
    baseline = BASELINES[args.city]
    command, actor = checked(baseline)
    print(f'Audited {baseline.city}/{baseline.arm} adapter ready for retry: {baseline.terminal_sha}', flush=True)
    if args.check:
        return
    infer(baseline, command, actor)
    sender = Path(__file__).with_name('transfer_stage2_portable_val.py')
    sent = json.loads(subprocess.check_output([sys.executable, str(sender), '--protocol', 'h4',
                           '--inference-run', baseline.retry], text=True))
    if (sent['status'], sent['city'], sent['arm']) != ('verified', baseline.city, baseline.arm):
        raise ValueError('Unexpected H4 recovery transfer')
    run_owned(PRIMARY, Path(baseline.retry).name+'_score', ['bash', 'scripts/score_stage4_pilot10_val_cpu.sh', baseline.retry, baseline.run])


if __name__=='__main__':
    main()
