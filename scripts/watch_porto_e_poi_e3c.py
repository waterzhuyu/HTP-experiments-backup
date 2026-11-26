#!/usr/bin/env python3
"""Finish the four matched Porto E3-c POI arms and run their frozen comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from stage_porto_e_poi_e3c_backup import (
    CORPUS, CORPUS_SHA, PREFIX, SOURCES, VERIFICATION, VERIFICATION_SHA,
    check_given_route_primary, checked, source,
)
from watch_e2_chengdu_raw import OBSERVE, call, exists, observe
from watch_paired_gpu_workflow import BACKUP, HOSTS, PRIMARY, monitor
from watch_stage3_equant_pilot10 import CPU, digest, read_expected, run_owned


TASKS = ('next_road', 'given_route')
ARMS = ('masked', 'poi')
EVAL = 'htp_reproduction.stage3_e_poi_pilot10_eval'
KEYS = [(task, arm) for task in TASKS for arm in ARMS]
OLD = (
    ('masked', '291796', '1192469344', '/tmp/htp_porto_e_poi_transport_masked_val_npYxCT'),
    ('poi', '373409', '1192907531', 'scripts/wait_porto_e_poi_next_road_poi_retry.sh'),
)
GUARD = r"""
set -euo pipefail
gpu=$1
shift
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --frozen python -c '
import sys
from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved

try:
    idle_unreserved(int(sys.argv[1]))
except RuntimeError as error:
    if str(error).startswith("GPU no longer idle;"):
        sys.exit(75)
    raise
' "$gpu"
exec "$@"
"""
FIT = r"""
set -euo pipefail
gpu=$1
engineering=$2
sft=$3
proof=$4
shift 4
for path in "$engineering" "$sft" "$proof"; do test ! -e "$path"; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p artifacts/logs
set -o noclobber
trainer=htp_reproduction.stage3_e_poi_pilot10_sft
uv run --frozen python -m "$trainer" "$@" --mode engineering --gpu "$gpu" --output "$engineering" \
    > "artifacts/logs/${engineering##*/}.log" 2>&1
uv run --frozen python -m "$trainer" "$@" --mode full --gpu "$gpu" --engineering-run "$engineering" --output "$sft" \
    > "artifacts/logs/${sft##*/}.log" 2>&1
sha=$(sha256sum "$sft/run.json" | cut -d' ' -f1)
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --frozen python -m htp_reproduction.verify_stage3_e_poi_pilot10_sft \
    --sft-run "$sft" --sft-sha256 "$sha" --engineering-run "$engineering" --output "$proof" \
    > "artifacts/logs/${proof##*/}.log" 2>&1
"""
INFER = r"""
set -euo pipefail
gpu=$1
log=$2
shift 2
set -o noclobber
CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
    uv run --frozen python -m "$@" >"$log" 2>&1
"""
RETIRE = r"""
import os
from pathlib import Path
import signal
import sys
import time

jobs = list(zip(*(iter(sys.argv[1:]),) * 7, strict=True))

def check(job):
    pid, tick, launcher, src, prediction, score, log = job
    proc = Path('/proc') / pid
    stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    argv = (proc / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    if (stat[19] != tick or stat[0] == 'Z' or argv[:2] != ['bash', launcher]
            or (src and src not in argv)):
        raise ValueError('Legacy Porto E-POI retry identity changed')
    if any(Path(path).exists() for path in (prediction, score, log)):
        raise ValueError('An authoritative Porto E-POI retry already started')
    return proc, stat[0]

owners = []
try:
    for job in jobs:
        check(job)
        pid = int(job[0])
        os.kill(pid, signal.SIGSTOP)
        owners.append(pid)
    for job in jobs:
        for _ in range(20):
            proc, state = check(job)
            if state == 'T':
                break
            time.sleep(.1)
        if state != 'T':
            raise RuntimeError('Retry owner did not stop for handoff')
        for child in (proc / 'task' / job[0] / 'children').read_text().split():
            name = Path('/proc') / child / 'comm'
            if name.exists() and name.read_text().strip() != 'sleep':
                raise RuntimeError('A retry worker child is already active')
    for pid in owners:
        os.kill(pid, signal.SIGTERM)
    print('retired')
finally:
    for pid in owners:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass
"""


def stem(task, arm, host):
    return f'{PREFIX}_{task}_{arm}_math_{host}_seed42'


def given_paths(arm, host):
    name = stem('given_route', arm, host)
    return (f'artifacts/checks/{name}_engineering_attempt1',
            f'artifacts/runs/porto/{name}_sft_attempt1',
            f'artifacts/checks/{name}_sft_terminal_attempt1.json')


def paths(task, arm, host):
    name = stem(task, arm, host if task == 'given_route' else PRIMARY)
    tail = 'val_attempt1' if task == 'given_route' else 'val_retry_attempt2'
    tag = f'{name}_{tail}'
    return f'artifacts/inference/{tag}', f'artifacts/diagnostics/{tag}_scored', f'artifacts/logs/{tag}.log'


def common(task, arm):
    return ['--corpus', CORPUS, '--corpus-sha256', CORPUS_SHA,
            '--verification', VERIFICATION, '--verification-sha256', VERIFICATION_SHA,
            '--task', task, '--arm', arm]


def verify_inputs():
    for arm in ARMS:
        receipt = checked(arm)
        print(f'{BACKUP}: {digest(BACKUP, receipt)} {receipt}', flush=True)
        model, terminal, _ = source(arm)
        train, proof, _ = SOURCES[arm]
        for host in HOSTS:
            if (digest(host, model + '/run.json'), digest(host, terminal)) != (train, proof):
                raise ValueError('Exact independently certified E-POI models required')
            inf, score, log = paths('next_road', arm, host)
            if any(exists(host, file) for file in (inf, score, log)):
                raise ValueError('A native next-road retry already owns its observed path')
            check_outputs(host, arm)
    print('Both given-route arms have matching TRAIN and VAL entries on both GPU hosts.', flush=True)


def check_outputs(host, arm):
    suffix = '_3090s' if host == BACKUP else ''
    pre = f'artifacts/checks/{PREFIX}_given_route_{arm}_seed42_20261122_preflight{suffix}_attempt1/run.json'
    val = f'artifacts/checks/{PREFIX}_given_route_{arm}_val_preflight{suffix}_seed42_20261122_attempt1/run.json'
    shared = dict(status='completed', task='given_route', arm=arm, seed=42, corpus_sha256=CORPUS_SHA,
                  verification_sha256=VERIFICATION_SHA, test_dispatch_allowed=False)
    preflight = read_expected(host, pre, **shared)
    if preflight['budget']['total_updates'] != 1606:
        raise ValueError('Expected the original two-epoch given-route budget')
    read_expected(host, val, operation='preflight', requested=2422, labeled=2422, **shared)
    for file in (*given_paths(arm, host), *paths('given_route', arm, host)):
        if exists(host, file) or exists(host, f'artifacts/logs/{Path(file).name}.log'):
            raise ValueError('An original E3-c given-route attempt already owns this path')


def retire():
    args = []
    for arm, pid, tick, launcher in OLD:
        name = stem('next_road', arm, PRIMARY)
        failed = f'artifacts/inference/{name}_val_attempt1/run.json'
        run = read_expected(PRIMARY, failed, status='failed', gpu_hours=0, arm=arm, task='next_road',
                            operation='infer', sft_sha256=SOURCES[arm][0], terminal_sha256=SOURCES[arm][1])
        if "GPU no longer idle; refusing CUDA allocation:" not in run['error'] or run.get('completed_samples', 0):
            raise ValueError('An entire independent validation retry requires a real pre-CUDA refusal')
        input_path = source(arm)[0] if arm == 'masked' else ''
        args.extend((pid, tick, launcher, input_path, *paths('next_road', arm, PRIMARY)))
    if call(PRIMARY, 'python3', '-c', RETIRE, *args) != 'retired':
        raise RuntimeError('The two idle retry owners did not retire')


def execute(task, arm, phase, host, gpu, *, fit_host=None):
    invocation = ['bash', '-c', GUARD, 'bash', str(gpu)]
    if task == 'given_route':
        engineering, sft, terminal = given_paths(arm, fit_host or host)
    else:
        sft, terminal, _ = source(arm)
    if phase == 'sft':
        cmd = ['bash', '-c', FIT, 'bash', str(gpu), engineering, sft, terminal, *common(task, arm)]
        run_owned(host, f'{stem(task, arm, host)}_sft', invocation + cmd, gpu=gpu)
        read_expected(host, terminal, status='passed', task=task, arm=arm, corpus_sha256=CORPUS_SHA,
                      test_dispatch_allowed=False)
        return host
    prediction, _, log = paths(task, arm, host)
    tag = Path(prediction).name
    cmd = ['bash', '-c', INFER, 'bash', str(gpu), log, EVAL, *common(task, arm),
           '--operation', 'infer', '--gpu', str(gpu), '--output', prediction,
           '--sft-run', sft, '--sft-sha256', digest(host, sft + '/run.json'),
           '--terminal', terminal, '--terminal-sha256', digest(host, terminal)]
    run_owned(host, tag, invocation + cmd, gpu=gpu)
    read_expected(host, f'{prediction}/run.json', status='completed', operation='infer', task=task, arm=arm,
                  variant='E3-c', requested=2422, completed_samples=2422, corpus_sha256=CORPUS_SHA)
    return prediction


def score(key, completed):
    task, arm = key
    host, prediction = completed[key]
    if host == BACKUP:
        transfer = Path(__file__).with_name('transfer_stage2_portable_val.py')
        plan = json.loads(subprocess.check_output([sys.executable, str(transfer), '--protocol', 'poi',
                                                    '--inference-run', prediction], text=True))
        if (plan['status'], plan['variant'], plan['task'], plan['arm']) != ('verified', 'E3-c', task, arm):
            raise ValueError('Only this complete, certified E3-c validation may be imported')
    _, directory, _ = paths(task, arm, host)
    run_owned(PRIMARY, Path(directory).name, [*CPU, 'scripts/score_stage3_cached_vocab.py', EVAL, *common(task, arm),
        '--operation', 'score', '--predictions', prediction,
        '--predictions-sha256', digest(PRIMARY, f'{prediction}/run.json'), '--output', directory])
    read_expected(PRIMARY, f'{directory}/run.json', status='completed', operation='score', task=task,
                  arm=arm, variant='E3-c', requested=2422, corpus_sha256=CORPUS_SHA)
    return directory


def check_resume(masked_pid, masked_ticks, masked_log):
    name = stem('given_route', 'masked', BACKUP)
    log = Path(masked_log)
    if (not masked_pid.isdecimal() or not masked_ticks.isdecimal()
            or log.parent != Path('artifacts/logs') or not log.name.startswith(f'{name}_sft.launcher.')
            or log.suffix != '.log'):
        raise ValueError('Use the actual original masked SFT PID, start ticks and launcher log')
    state = call(BACKUP, 'bash', '-c', OBSERVE, 'bash', masked_pid, masked_ticks, masked_log + '.exit')
    if state not in ('live', '0') or not exists(BACKUP, masked_log):
        raise ValueError(f'Original masked training cannot be adopted: {state}')
    _, masked_fit, _ = given_paths('masked', BACKUP)
    read_expected(BACKUP, masked_fit + '/run.json', status='running' if state == 'live' else 'completed',
                  task='given_route', arm='masked', seed=42, corpus_sha256=CORPUS_SHA,
                  verification_sha256=VERIFICATION_SHA, test_dispatch_allowed=False)

    check_given_route_primary()
    checked('masked')
    next_fit, next_terminal, _ = source('masked')
    for host in HOSTS:
        if (digest(host, next_fit + '/run.json'), digest(host, next_terminal)) != SOURCES['masked'][:2]:
            raise ValueError(f'{host}: trained next-road masked model differs')
        for key in (('next_road', 'masked'), ('given_route', 'poi'), ('given_route', 'masked')):
            if any(exists(host, path) for path in paths(*key, host)):
                raise ValueError(f'{host}: existing {key} validation requires reconciliation')
    print(f'Authenticated Porto masked fit {BACKUP}:{masked_pid}/{masked_ticks} ({state}) '
          'and both remaining validation inputs.', flush=True)


def resume_dispatch(task, arm, phase, host, gpu):
    if (task, arm) == ('given_route', 'poi'):
        if phase != 'infer':
            raise ValueError('Only inference is authorized for the completed given-route POI adapter')
        return execute(task, arm, phase, host, gpu, fit_host=BACKUP)
    return execute(task, arm, phase, host, gpu)


def resume(masked_job):
    check_resume(*masked_job)
    masked_log = masked_job[2]

    def complete_masked():
        if observe(BACKUP, (*masked_job, masked_log + '.exit')) != 0:
            raise RuntimeError(f'Original masked SFT failed: {masked_log}')
        _, _, terminal = given_paths('masked', BACKUP)
        read_expected(BACKUP, terminal, status='passed', task='given_route', arm='masked',
                      corpus_sha256=CORPUS_SHA, test_dispatch_allowed=False)
        key = ('given_route', 'masked')
        monitor({key: [key]}, execute, score, 'Porto E3-c masked given route',
                trained_hosts={key: BACKUP})

    paired = [('given_route', 'poi'), ('next_road', 'masked')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        masked = pool.submit(complete_masked)
        paired_result = pool.submit(monitor, {key: [key] for key in paired},
                                    resume_dispatch, score, 'Porto E3-c ready adapters',
                                    trained_hosts=dict.fromkeys(paired, HOSTS))
        paired_result.result()
        masked.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-masked', nargs=3, metavar=('PID', 'START_TICKS', 'LOG'))
    parser.add_argument('--check-resume', action='store_true')
    args = parser.parse_args()
    if args.check_resume:
        if args.resume_masked is None:
            parser.error('--check-resume requires --resume-masked')
        check_resume(*args.resume_masked)
        return
    if args.resume_masked is not None:
        resume(args.resume_masked)
        return
    verify_inputs()
    retire()
    groups = {key: [key] for key in KEYS}
    scores = {}

    def score_and_store(key, completed):
        scores[key] = score(key, completed)

    monitor(groups, execute, score_and_store, 'Porto E3-c E-POI',
            trained_hosts=dict.fromkeys([('next_road', arm) for arm in ARMS], HOSTS))
    args = []
    for (task, arm), path in scores.items():
        flag = f'--{"route" if task == "given_route" else "next"}-{arm}'
        args.extend((flag, path, flag + '-sha256', digest(PRIMARY, path + '/run.json')))
    output = f'artifacts/diagnostics/{PREFIX}_e3c_comparison_seed42_20261122_workflow_attempt1.json'
    run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e_poi_pilot10_compare',
        '--corpus', CORPUS, '--corpus-sha256', CORPUS_SHA, *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city='porto', seed=42, test_dispatch_allowed=False)
    print(f'{output} {digest(PRIMARY, output)}', flush=True)


if __name__ == '__main__':
    main()
