#!/usr/bin/env python3
"""Finish Porto's three E3-c E4 arms through their exact two-task VAL pairing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
import subprocess
import sys
import time

from watch_e2_chengdu_raw import OBSERVE, call, exists, observe
from watch_stage2_porto_destination_fallback import BACKUP, PRIMARY, status
from watch_stage3_equant_pilot10 import CPU, GpuUnavailable, digest, read_expected, run_owned


CITY = 'porto'
PREFIX = 'stage3_porto_e4_pilot10'
PACKET = f'artifacts/stage3_tasks/{PREFIX}_train_packet_seed42_20261122_attempt1'
PACKET_SHA = '9abaa401acc6f165e8bf8bddc4136a93aeecb878e668296de1294a41c807746a'
FEATURES = f'artifacts/diagnostics/{PREFIX}_start_features_4090s_from_3090s_cpu_seed42_20261122_attempt1'
FEATURES_SHA = '07041eacc3209f2a4f36303e40112c475ea312e75aca04cb68282da33407adc6'
READY = f'artifacts/checks/{PREFIX}_distill_weak_primary_readiness_20261122_attempt1.json'
BACKUP_READY = f'artifacts/checks/{PREFIX}_distill_weak_fallback_readiness_3090s_20261122_attempt1.json'
BACKUP_READY_SHA = 'de5ca6d3e1cd4c4abfb3be7c5e838bc7ce998aecc85abc17b27ed2faf5dfd14a'
TRAINER = 'scripts/run_e4_pilot10_20261122.sh'
VALIDATOR = 'scripts/run_e4_pilot10_val_20261122.sh'
WEAK = 'distill_weak'
EXISTING = {'baseline': ('532067', '1191247305'), 'distill': ('532072', '1191247345')}
VAL_READINESS = {
    'baseline': ('stage3_porto_e4_baseline_val_adapter_readiness',
                 '2b5ef518c6fa4779e593bce6ce9888ec2945b51702daca88f4fd60c5471d2456'),
    'distill': ('stage3_e4_pilot10_val_adapter_readiness',
                'bb3c852fc6212d7fa67b1e2de79750423c0277905ad953bc2a1afa02078757fa'),
}
LEGACY_ATTEMPT = '3090s_attempt1'
TASKS = ('next_road', 'given_route')
PUBLIC = {
    'next_road': ('cb80ff600783d95758b2e0cbb5094c7041df8138607c230cd210c9f9f64356a9', 2364, 595548),
    'given_route': ('8650afb1e0324b0a0cc0b7d9e91e60626656365f4a8f239b70bf498bcff42e0e', 2422, 641838),
}
PROCESS = r"""
from pathlib import Path
import sys

pid, tick, arm, check_owner = sys.argv[1:]
path = Path('/proc') / pid
try:
    stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    args = (path / 'cmdline').read_bytes().decode().split('\0')
except FileNotFoundError:
    print('gone')
else:
    if stat[0] == 'Z' or stat[19] != tick:
        print('gone')
    elif check_owner == '1' and not (
        ('/tmp/htp_wait_porto_e4_val_3090s_20261122.sh' in args and arm in args)
        or ('scripts/run_e4_pilot10_val_20261122.sh' in args and arm in args and '--infer-only' in args)):
        raise ValueError(f'Unexpected E4 validation owner: {pid}')
    else:
        print('live')
"""
RETIRE_WAITER = r"""
from pathlib import Path
import os
import signal
import sys

pid, tick, arm, *outputs = sys.argv[1:]
pid = int(pid)
proc = Path('/proc') / str(pid)

def waiting():
    raw = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    args = (proc / 'cmdline').read_bytes().split(b'\0')
    return (raw[19] == tick and raw[0] != 'Z'
            and b'/tmp/htp_wait_porto_e4_val_3090s_20261122.sh' in args
            and arm.encode() in args and not any(Path(path).exists() for path in outputs))

if not waiting():
    raise ValueError('Legacy validation waiter is no longer exclusively waiting for a GPU')
os.kill(pid, signal.SIGSTOP)
try:
    children = (proc / 'task' / str(pid) / 'children').read_text().split()
    if (not waiting() or any((Path('/proc') / child / 'comm').read_text().strip() != 'sleep' for child in children)):
        raise ValueError('Legacy validation waiter has begun additional work')
    os.kill(pid, signal.SIGTERM)
finally:
    os.kill(pid, signal.SIGCONT)
print('retired')
"""

GPU_PRECHECK = r"""
set -euo pipefail
gpu=$1
shift
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run --frozen python - "$gpu" <<'GPUCHECK'
import sys

from htp_reproduction.diagnose_pilot10_sft_replay import idle_unreserved

try:
    idle_unreserved(int(sys.argv[1]))
except RuntimeError as error:
    if str(error).startswith(("Real argv reserves GPU:", "GPU no longer idle;")):
        sys.exit(75)
    raise
GPUCHECK
exec "$@"
"""

CHECK_PRIMARY = r"""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from htp_reproduction.common import dump_json, revision
from htp_reproduction.h1_sources import Evidence
from htp_reproduction.stage2_pilot10_model_source import owned
from htp_reproduction.stage3_e4_pilot10_student_sft import TrainData, bind_base

torch.set_num_threads(1)
packet, packet_sha, features, feature_sha, output = sys.argv[1:]
evidence = Evidence()
args = SimpleNamespace(packet=owned(Path(packet)), packet_sha256=packet_sha, features=owned(Path(features)),
                       features_sha256=feature_sha, mode='full', arm='distill_weak')
data = TrainData(args, evidence)
base = bind_base(evidence)
counts = np.bincount(data.weak).tolist()
if (data.n != 51377 or len(data.weak) != data.n or counts != [13028, 25564, 12785]
        or data.features.shape != (2266141, 256) or data.record['planned_updates'] != 3172):
    raise ValueError('Exact Porto E3-c teacher and TRAIN-only weak label expectations differ')
evidence.recheck()
dump_json(Path(output), dict(kind='stage3_e4_porto_e3c_weak_readiness', status='passed', city='porto',
    variant='E3-c', arm='distill_weak', seed=42, split='train', test_dispatch_allowed=False, gpu_hours=0,
    weak_counts=counts, weak_train_rows=len(data.weak), feature_width=data.features.shape[1],
    train_road_rows=len(data.features), optimizer_updates_verified=data.record['planned_updates'],
    actual_optimizer_updates=0, git_revision=revision(), packet_sha256=packet_sha, features_sha256=feature_sha,
    base_model_files_sha256=base, source_sha256=evidence.hashes))
"""


def student(arm, attempt):
    run = f'{PREFIX}_{arm}_student_seed42_20261122_{attempt}'
    return f'artifacts/runs/porto/{run}', f'artifacts/checks/{run}_terminal.json'


def prediction(arm, task, attempt):
    return f'artifacts/inference/{PREFIX}_{arm}_{task}_val_seed42_20261122_{attempt}'


def score_path(arm, task, attempt):
    return f'artifacts/diagnostics/{Path(prediction(arm, task, attempt)).name}_scored'


def ready():
    for host in (PRIMARY, BACKUP):
        for path, want in ((PACKET + '/run.json', PACKET_SHA), (FEATURES + '/run.json', FEATURES_SHA)):
            if digest(host, path) != want:
                raise ValueError(f'{host}: Approved E4 TRAIN manifest differs')
        for task, (layout, labels, tokens) in PUBLIC.items():
            suffix = '_3090s' if host == BACKUP else ''
            path = f'artifacts/checks/{PREFIX}_{task}_val_preflight{suffix}_seed42_20261122_attempt1/run.json'
            read_expected(host, path, kind='stage3_e4_pilot10_eval', operation='preflight', status='completed',
                          city=CITY, variant='E3-c', task=task, packet_sha256=PACKET_SHA, requested=2422, labeled=labels,
                          prefix_tokens=tokens, public_layout_sha256=layout, seed=42, test_dispatch_allowed=False,
                          type_evaluation_allowed=False)
    for script in (TRAINER, VALIDATOR):
        if digest(PRIMARY, script) != digest(BACKUP, script):
            raise ValueError('E4 phase launcher bytes differ across hosts')
    if digest(BACKUP, BACKUP_READY) != BACKUP_READY_SHA:
        raise ValueError('Expected authentic backup weak-label certificate')
    if not exists(PRIMARY, READY):
        run_owned(PRIMARY, 'stage3_porto_e4_e3c_weak_primary_readiness', [
            *CPU, '-c', CHECK_PRIMARY, PACKET, PACKET_SHA, FEATURES, FEATURES_SHA, READY])
    for host, path in ((PRIMARY, READY), (BACKUP, BACKUP_READY)):
        read_expected(host, path, status='passed', city=CITY, arm=WEAK, seed=42, split='train',
                      test_dispatch_allowed=False, packet_sha256=PACKET_SHA, features_sha256=FEATURES_SHA,
                      optimizer_updates_verified=3172, actual_optimizer_updates=0,
                      weak_train_rows=51377, train_road_rows=2266141, weak_counts=[13028, 25564, 12785], feature_width=256)
        print(f'{host}: weak-label TRAIN and frozen two-task VAL validated, {digest(host, path)}', flush=True)


def complete_fit(host, arm, attempt):
    sft, terminal = student(arm, attempt)
    r = read_expected(host, terminal, kind='stage3_e4_pilot10_student_sft_terminal', status='passed',
                      variant='E3-c', city=CITY, arm=arm, packet_sha256=PACKET_SHA, seed=42,
                      test_dispatch_allowed=False, source_run_sha256=digest(host, f'{sft}/run.json'))
    read_expected(host, f'{sft}/run.json', kind='stage3_e4_pilot10_student_sft', mode='full', status='completed',
                  arm=arm, city=CITY, packet_sha256=PACKET_SHA, seed=42, planned_updates=3172,
                  counts_for_formal_comparison=True, test_dispatch_allowed=False,
                  features_sha256=None if arm == 'baseline' else FEATURES_SHA)
    return sft, terminal, r


def inference_ready(host, arm, attempt):
    for task in TASKS:
        path = f'{prediction(arm, task, attempt)}/run.json'
        if not exists(host, path):
            return False
        r = read_expected(host, path, operation='infer', variant='E3-c', city=CITY, task=task, arm=arm,
                          packet_sha256=PACKET_SHA, requested=2422, test_dispatch_allowed=False)
        if r['status'] == 'failed':
            raise RuntimeError(f'{host}: existing inference failed, {path}')
        if r['status'] != 'completed':
            return False
    return True


def legacy(arm):
    attempt = '3090s_attempt1'
    pid, tick = EXISTING[arm]
    first = True
    while True:
        try:
            if inference_ready(BACKUP, arm, attempt):
                complete_fit(BACKUP, arm, attempt)
                return score(BACKUP, arm, attempt)
            alive = call(BACKUP, 'python3', '-c', PROCESS, pid, tick, arm, '1' if first else '0')
            if alive != 'live':
                raise RuntimeError(f'Existing Porto E4 {arm} owner exited before both predictions completed')
            if first:
                print(f'Retained existing Porto E4 {arm} training-to-VAL watcher PID {pid}/{tick}', flush=True)
                first = False
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(45)


def verify_val_fallback(arm):
    kind, expected_sha = VAL_READINESS[arm]
    ready_path = f'artifacts/checks/{PREFIX}_{arm}_4090s_val_adapter_ready_seed42_20261122_attempt1.json'
    if digest(PRIMARY, ready_path) != expected_sha:
        raise ValueError(f'Frozen Porto E4 {arm} adapter receipt changed')
    sft, terminal, _ = complete_fit(BACKUP, arm, LEGACY_ATTEMPT)
    read_expected(PRIMARY, ready_path, kind=kind, status='passed', city=CITY, variant='E3-c', arm=arm,
                  seed=42, split='validation', gpu_hours=0, test_dispatch_allowed=False, real_validation_model_calls=0,
                  sft_sha256=digest(BACKUP, f'{sft}/run.json'), terminal_sha256=digest(BACKUP, terminal),
                  packet_sha256=PACKET_SHA)
    complete_fit(PRIMARY, arm, LEGACY_ATTEMPT)


def val_attempt(host):
    return LEGACY_ATTEMPT if host == BACKUP else '4090s_val_from_3090s_attempt1'


def enroll_val(arm):
    for host in (PRIMARY, BACKUP):
        attempt = val_attempt(host)
        outputs = [name for task in TASKS for name in (
            prediction(arm, task, attempt), 'artifacts/logs/' + Path(prediction(arm, task, attempt)).name + '.log')]
        if any(exists(host, path) for path in outputs):
            raise RuntimeError(f'Observe the existing {host} {arm} inference before another launch')
        if host == BACKUP:
            pid, tick = EXISTING[arm]
            if call(host, 'python3', '-c', PROCESS, pid, tick, arm, '1') == 'live':
                if call(host, 'python3', '-c', RETIRE_WAITER, pid, tick, arm, *outputs) != 'retired':
                    raise RuntimeError(f'The fixed-device {arm} waiter was not retired')
    print(f'Porto E4 {arm} verified VAL queued on both hosts', flush=True)


def dual_validation(arm):
    for host, gpu in idle((PRIMARY, BACKUP)):
        sft, terminal, _ = complete_fit(host, arm, LEGACY_ATTEMPT)
        attempt = val_attempt(host)
        launch = ['bash', VALIDATOR, '--infer-only', CITY, arm, sft, terminal, '--gpu', str(gpu), attempt]
        try:
            run_owned(host, f'{PREFIX}_{arm}_{attempt}_val',
                      ['bash', '-c', GPU_PRECHECK, 'bash', str(gpu), *launch], gpu=gpu)
        except GpuUnavailable:
            continue
        if not inference_ready(host, arm, attempt):
            raise RuntimeError(f'{arm} lacks full frozen E4 predictions')
        return score(host, arm, attempt)


def adopt_weak(details):
    if details is None:
        return None
    host, gpu, pid, tick, log = details
    if host not in (PRIMARY, BACKUP) or not all(value.isdecimal() for value in (gpu, pid, tick)):
        raise ValueError('Adopt exact E4 weak producer host, GPU, PID and tick')
    attempt = f'{host}_e3c_weak_workflow_attempt1'
    name = re.escape(f'{PREFIX}_{attempt}_sft')
    if not re.fullmatch(rf'artifacts/logs/{name}\.launcher\.[a-zA-Z0-9]+\.log', log):
        raise ValueError('Unexpected weak producer log')
    terminal = f'{log}.exit'
    job = (pid, tick, log, terminal)
    state = call(host, 'bash', '-c', OBSERVE, 'bash', pid, tick, terminal)
    if state not in ('0', 'live'):
        raise ValueError(f'Weak arm producer did not authenticate: {state}')
    if state == 'live':
        inspect = "import sys,json; from pathlib import Path; print(json.dumps(Path(f'/proc/{sys.argv[1]}/cmdline').read_bytes().decode().split(chr(0))[:-1]))"
        args = json.loads(call(host, 'python3', '-c', inspect, pid))
        exact = [terminal, 'flock', '-n', '-E', '75', f'artifacts/gpu_locks/pilot10_dispatch_gpu_{gpu}.lock',
                 'bash', TRAINER, CITY, WEAK, '--gpu', gpu, attempt, FEATURES]
        if args[-len(exact):] != exact:
            raise ValueError('Live process does not own the exact Porto E4 weak-label fit')
    print(f'Adopting Porto E4 weak fit at {host} GPU {gpu} PID {pid}/{tick}', flush=True)
    return host, attempt, job


def idle(hosts):
    while True:
        for host in hosts:
            try:
                gpus = status(host)['idle']
            except (OSError, subprocess.SubprocessError):
                continue
            for gpu in gpus:
                yield host, gpu
        time.sleep(45)


def weak(adopted=None):
    if adopted is None:
        for host, gpu in idle((PRIMARY, BACKUP)):
            attempt = f'{host}_e3c_weak_workflow_attempt1'
            try:
                run_owned(host, f'{PREFIX}_{attempt}_sft',
                          ['bash', TRAINER, CITY, WEAK, '--gpu', str(gpu), attempt, FEATURES], gpu=gpu)
            except GpuUnavailable:
                continue
            break
    else:
        host, attempt, job = adopted
        if observe(host, job) != 0:
            raise RuntimeError(f'Adopted Porto E4 weak fit failed: {job[2]}')
    sft, terminal, _ = complete_fit(host, WEAK, attempt)
    for _, eval_gpu in idle((host,)):
        try:
            run_owned(host, f'{PREFIX}_{attempt}_val',
                      ['bash', VALIDATOR, '--infer-only', CITY, WEAK, sft, terminal, '--gpu', str(eval_gpu), attempt],
                      gpu=eval_gpu)
        except GpuUnavailable:
            continue
        break
    if not inference_ready(host, WEAK, attempt):
        raise RuntimeError('Weak-label arm lacks full frozen E4 predictions')
    return score(host, WEAK, attempt)


def score(host, arm, attempt):
    for task in TASKS:
        if host == BACKUP:
            current = prediction(arm, task, attempt)
            script = Path(__file__).with_name('transfer_stage2_portable_val.py')
            r = json.loads(subprocess.check_output([sys.executable, str(script), '--protocol', 'e4',
                                                   '--inference-run', current], text=True))
            if (r['status'], r['city'], r['arm'], r['task'], r['inference']) != (
                    'verified', CITY, arm, task, current):
                raise ValueError('Only this registered E4 prediction manifest may be transferred')
    complete = {}
    for task in TASKS:
        directory = score_path(arm, task, attempt)
        source = prediction(arm, task, attempt)
        sha = digest(PRIMARY, source + '/run.json')
        if not exists(PRIMARY, directory):
            run_owned(PRIMARY, Path(directory).name, [*CPU, '-m', 'htp_reproduction.stage3_e4_pilot10_eval',
                '--operation', 'score', '--arm', arm, '--task', task, '--packet', PACKET, '--packet-sha256', PACKET_SHA,
                '--predictions', source, '--predictions-sha256', sha, '--output', directory])
        read_expected(PRIMARY, directory + '/run.json', status='completed', operation='score', city=CITY,
                      variant='E3-c', arm=arm, task=task, requested=2422, packet_sha256=PACKET_SHA,
                      seed=42, test_dispatch_allowed=False, type_evaluation_allowed=False)
        complete[task] = (directory, digest(PRIMARY, f'{directory}/run.json'))
    return complete


def compare(scores):
    args = []
    for arm, tasks in scores.items():
        for task, (path, sha) in tasks.items():
            name = f'--{arm}-{task}'.replace('_', '-')
            args.extend((name, path, name + '-sha256', sha))
    output = f'artifacts/diagnostics/{PREFIX}_e3c_comparison_seed42_20261122_workflow_attempt1.json'
    if not exists(PRIMARY, output):
        run_owned(PRIMARY, Path(output).stem, [*CPU, '-m', 'htp_reproduction.stage3_e4_pilot10_compare',
                                             *args, '--output', output])
    read_expected(PRIMARY, output, status='completed', city=CITY, packet_sha256=PACKET_SHA,
                  seed=42, test_dispatch_allowed=False)
    print(f'Completed {output} {digest(PRIMARY, output)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--adopt-weak', nargs=5, metavar=('HOST', 'GPU', 'PID', 'TICKS', 'LOG'))
    parser.add_argument('--baseline-dual', action='store_true')
    parser.add_argument('--distill-dual', action='store_true')
    args = parser.parse_args()
    ready()
    adopted = adopt_weak(args.adopt_weak)
    dual = [arm for arm in EXISTING if getattr(args, arm + '_dual')]
    for arm in dual:
        verify_val_fallback(arm)
    if args.check:
        return
    for host in (PRIMARY, BACKUP):
        if adopted is not None and host == adopted[0]:
            continue
        sft, terminal = student(WEAK, f'{host}_e3c_weak_workflow_attempt1')
        if any(exists(host, p) for p in (sft, terminal)):
            raise RuntimeError('A weak-label attempt already exists; inspect it before launching another')
    for arm in dual:
        enroll_val(arm)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {arm: pool.submit(dual_validation if arm in dual else legacy, arm) for arm in EXISTING}
        tasks[WEAK] = pool.submit(weak, adopted)
        compare({arm: job.result() for arm, job in tasks.items()})


if __name__ == '__main__':
    main()
